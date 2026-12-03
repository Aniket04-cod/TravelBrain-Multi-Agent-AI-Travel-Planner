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
    [f"### Day {n}: Explore\nMorning walk." for n in range(1, 4)]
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
