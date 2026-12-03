"""Shared state passed between every node of the travel graph."""

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage


# =========================
# Reducers
# =========================
#
# The research agents run in parallel, so any key more than one of them
# writes needs a reducer - LangGraph refuses two plain writes to the same
# key in one step. Both reducers below also treat ``None`` as "reset",
# which lets every new request start its counters from zero even though
# the checkpointer carries the rest of the thread's state forward.


def add_or_reset(current: int | None, update: int | None) -> int:
    """Sum per-node deltas; ``None`` resets the counter for a new request."""

    if update is None:
        return 0

    return (current or 0) + update


def extend_or_reset(current: list | None, update: list | None) -> list:
    """Concatenate per-node lists; ``None`` resets the list for a new request."""

    if update is None:
        return []

    return [*(current or []), *update]


class TravelState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str

    # Structured constraints extracted by the intake agent (TripRequest dump).
    trip: dict[str, Any]

    flight_results: str
    hotel_results: str
    weather_results: str
    itinerary: str

    # Output of the itinerary critic and how many redrafts it has asked for.
    critique: dict[str, Any]
    revision_count: int

    llm_calls: Annotated[int, add_or_reset]
    agent_errors: Annotated[list[str], extend_or_reset]


def initial_state(user_query: str) -> TravelState:
    """
    Build the input for one request.

    ``trip`` is deliberately absent: on a follow-up message in the same
    thread the checkpointer still holds the previous trip, and the intake
    agent merges the new message into it.
    """

    from langchain_core.messages import HumanMessage

    return {
        "messages": [HumanMessage(content=user_query)],
        "user_query": user_query,
        "flight_results": "",
        "hotel_results": "",
        "weather_results": "",
        "itinerary": "",
        "critique": {},
        "revision_count": 0,
        "llm_calls": None,
        "agent_errors": None,
    }
