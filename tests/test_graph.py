"""End-to-end runs of the compiled graph with a fake LLM and stubbed tools."""

import asyncio
import importlib
import threading
import time

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from src.config.session import Credentials, get_credentials, use_credentials
from src.graph.graph import RESEARCH_AGENTS, build_graph
from src.graph.state import initial_state
from tests.conftest import prompt_text

ITINERARY = "\n".join(
    [f"### Day {n}: Explore Rome\nMorning walk." for n in range(1, 4)]
    + ["Total estimated cost: 900 EUR"]
)


def responder(messages):
    text = prompt_text(messages)

    if "Generate the final travel response" in text:
        return "FINAL PLAN\n" + ITINERARY
    if "Create a complete travel itinerary" in text:
        return ITINERARY
    return "Fly DEL -> FCO"


@pytest.fixture
def graph(fake_llm, fake_tools):
    fake_llm.responder = responder
    fake_llm.structured = {
        "TripRequest": {"destination": "Rome", "duration_days": 3, "budget_amount": 1000, "budget_currency": "EUR"}
    }
    return build_graph().compile(checkpointer=InMemorySaver())


def run(graph, query, thread="t1"):
    return graph.invoke(initial_state(query), {"configurable": {"thread_id": thread}})


def test_graph_produces_a_plan(graph):
    result = run(graph, "3 days in Rome, 1000 EUR")

    assert result["trip"]["destination"] == "Rome"
    assert result["messages"][-1].content.startswith("FINAL PLAN")
    assert "Hotel Lumiere" in str(result["hotel_results"])
    assert result["agent_errors"] == []
    # intake + flight + itinerary + final
    assert result["llm_calls"] == 4


def test_counters_reset_between_requests_on_one_thread(graph):
    run(graph, "3 days in Rome", thread="same")
    second = run(graph, "make it cheaper", thread="same")

    assert second["llm_calls"] == 4
    assert second["trip"]["destination"] == "Rome"


def test_one_failing_tool_does_not_fail_the_run(graph, fake_tools):
    fake_tools["tavily"] = RuntimeError("tavily 503")

    result = run(graph, "3 days in Rome")

    assert result["messages"][-1].content.startswith("FINAL PLAN")
    assert result["agent_errors"] == ["hotel_agent: tavily 503"]


def test_research_agents_run_in_parallel(graph, monkeypatch):
    windows = {}

    def slow(name, value):
        async def _call(*args, **kwargs):
            start = time.monotonic()
            await asyncio.sleep(0.3)
            windows[name] = (start, time.monotonic())
            return value
        return _call

    flight = importlib.import_module("src.agents.flight_agent")
    hotel = importlib.import_module("src.agents.hotel_agent")
    weather = importlib.import_module("src.agents.weather_agent")

    monkeypatch.setattr(flight, "aviation_mcp_call", slow("flight", "airports"))
    monkeypatch.setattr(hotel, "tavily_mcp_search", slow("hotel", "hotels"))
    monkeypatch.setattr(weather, "weather_mcp_search", slow("weather", "sunny"))
    monkeypatch.setattr(weather, "forecast_mcp_search", slow("forecast", "sunny"))

    run(graph, "3 days in Rome")

    # Every research call started before any of the others finished.
    latest_start = max(start for start, _ in windows.values())
    earliest_end = min(end for _, end in windows.values())
    assert latest_start < earliest_end


def test_session_credentials_reach_parallel_nodes(graph, monkeypatch):
    seen = {}

    flight = importlib.import_module("src.agents.flight_agent")
    real = flight.get_llm

    def spy():
        seen["key"] = get_credentials().groq_api_key
        seen["thread"] = threading.current_thread().name
        return real()

    monkeypatch.setattr(flight, "get_llm", spy)

    with use_credentials(Credentials(groq_api_key="gsk_session")):
        run(graph, "3 days in Rome")

    assert seen["key"] == "gsk_session"


def test_graph_topology():
    nodes = set(build_graph().compile().get_graph().nodes)

    assert {"intake_agent", "itinerary_agent", "final_agent", *RESEARCH_AGENTS} <= nodes


def test_critic_sends_a_bad_draft_back_once(fake_llm, fake_tools):
    drafts = iter([
        # Draft 1: two days and over budget.
        "### Day 1: Rome\n### Day 2: Rome\nTotal estimated cost: 1500 EUR",
        ITINERARY,
    ])
    prompts = []

    def responder(messages):
        text = prompt_text(messages)
        if "Create a complete travel itinerary" in text:
            prompts.append(text)
            return next(drafts)
        if "Generate the final travel response" in text:
            return "FINAL PLAN"
        return "flights"

    fake_llm.responder = responder
    fake_llm.structured = {
        "TripRequest": {"destination": "Rome", "duration_days": 3, "budget_amount": 1000, "budget_currency": "EUR"}
    }
    graph = build_graph().compile(checkpointer=InMemorySaver())

    result = run(graph, "3 days in Rome for 1000 EUR")

    assert result["revision_count"] == 1
    assert result["critique"]["passed"] is True
    assert result["llm_calls"] == 5
    # The rewrite prompt carried the reviewer's concrete complaints.
    assert "missing Day 3" in prompts[1]
    assert "50% over" in prompts[1]


def test_revision_loop_is_bounded(fake_llm, fake_tools, monkeypatch):
    critic = importlib.import_module("src.agents.critic_agent")
    monkeypatch.setattr(critic, "MAX_ITINERARY_REVISIONS", 2)

    def responder(messages):
        text = prompt_text(messages)
        if "Generate the final travel response" in text:
            assert "Automated review" in text  # unresolved issues are surfaced
            return "FINAL PLAN"
        return "### Day 1: Rome"  # never fixes the missing days

    fake_llm.responder = responder
    fake_llm.structured = {"TripRequest": {"destination": "Rome", "duration_days": 4}}
    graph = build_graph().compile(checkpointer=InMemorySaver())

    result = run(graph, "4 days in Rome")

    assert result["revision_count"] == 2
    assert result["critique"]["passed"] is False
    assert result["messages"][-1].content == "FINAL PLAN"


def test_stream_reports_each_node_and_the_revision(fake_llm, fake_tools, monkeypatch):
    drafts = iter(["### Day 1: Rome\nTotal estimated cost: 300 EUR", ITINERARY])

    def responder(messages):
        text = prompt_text(messages)
        if "Create a complete travel itinerary" in text:
            return next(drafts)
        if "Generate the final travel response" in text:
            return "FINAL PLAN"
        return "flights"

    fake_llm.responder = responder
    fake_llm.structured = {"TripRequest": {"destination": "Rome", "duration_days": 3}}

    runner = importlib.import_module("src.graph.runner")
    compiled = build_graph().compile(checkpointer=InMemorySaver())
    monkeypatch.setattr(runner, "get_travel_graph", lambda: compiled)
    monkeypatch.setattr(runner, "require", lambda *names: None)

    events = list(runner.stream_travel_agent("3 days in Rome", thread_id="s1"))
    nodes = [e["node"] for e in events if e["type"] == "node"]
    critic_events = [e for e in events if e.get("node") == "critic_agent"]

    assert events[0]["type"] == "start"
    assert nodes[0] == "intake_agent"
    assert set(nodes[1:4]) == {"flight_agent", "hotel_agent", "weather_agent"}
    assert nodes[4:] == ["itinerary_agent", "critic_agent", "itinerary_agent", "critic_agent", "final_agent"]
    assert [e["next"] for e in critic_events] == ["revise", "finalize"]
    assert events[-1]["type"] == "result"
    assert events[-1]["answer"] == "FINAL PLAN"
    assert events[-1]["revisions"] == 1
