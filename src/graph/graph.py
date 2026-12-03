"""Wires the agents together into the LangGraph workflow.

    START -> intake_agent -> +-> flight_agent  -+-> itinerary_agent -> critic_agent -> final_agent -> END
                             +-> hotel_agent   -+          ^                 |
                             +-> weather_agent -+          +---- revise -----+

The three research agents are independent of each other, so they run as a
parallel fan-out and join at the itinerary agent. The keys more than one of
them write (llm_calls, agent_errors, messages) all have reducers.

The critic checks the draft against the structured trip (days, budget,
destination) and sends it back for a rewrite, at most
MAX_ITINERARY_REVISIONS times.
"""

from functools import lru_cache

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from src.agents.critic_agent import FINALIZE, REVISE, critic_agent, route_after_critic
from src.agents.final_agent import final_agent
from src.agents.flight_agent import flight_agent
from src.agents.hotel_agent import hotel_agent
from src.agents.intake_agent import intake_agent
from src.agents.itinerary_agent import itinerary_agent
from src.agents.weather_agent import weather_agent
from src.clients.checkpointer import get_checkpointer
from src.config.session import require, resolve_database_url
from src.config.settings import CHECKPOINTER
from src.graph.state import TravelState

RESEARCH_AGENTS = ("flight_agent", "hotel_agent", "weather_agent")


def build_graph() -> StateGraph:
    """Build the uncompiled graph. Useful for tests and for visualisation."""

    graph = StateGraph(TravelState)

    graph.add_node("intake_agent", intake_agent)
    graph.add_node("flight_agent", flight_agent)
    graph.add_node("hotel_agent", hotel_agent)
    graph.add_node("weather_agent", weather_agent)
    graph.add_node("itinerary_agent", itinerary_agent)
    graph.add_node("critic_agent", critic_agent)
    graph.add_node("final_agent", final_agent)

    graph.add_edge(START, "intake_agent")

    # Fan out: the three research agents run in the same superstep.
    for agent in RESEARCH_AGENTS:
        graph.add_edge("intake_agent", agent)

    # Fan in: the itinerary waits for all three.
    graph.add_edge(list(RESEARCH_AGENTS), "itinerary_agent")

    graph.add_edge("itinerary_agent", "critic_agent")

    graph.add_conditional_edges(
        "critic_agent",
        route_after_critic,
        {REVISE: "itinerary_agent", FINALIZE: "final_agent"},
    )
    graph.add_edge("final_agent", END)

    return graph


@lru_cache(maxsize=4)
def _compiled_graph(database_url: str):
    return build_graph().compile(checkpointer=get_checkpointer(database_url))


@lru_cache(maxsize=1)
def _in_memory_graph():
    return build_graph().compile(checkpointer=InMemorySaver())


def get_travel_graph():
    """
    Compile the graph against whichever database the current session
    resolves to. One compiled graph is cached per distinct URL.

    With CHECKPOINTER=memory, threads live in process memory instead - handy
    for local development and demos where there is no PostgreSQL.
    """

    if CHECKPOINTER == "memory":
        return _in_memory_graph()

    require("DATABASE_URL")

    return _compiled_graph(resolve_database_url())
