"""Combines flight, hotel and weather results into a day-by-day itinerary."""

from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.prompts import (
    ITINERARY_AGENT_PROMPT,
    ITINERARY_REVISION_NOTE,
    ITINERARY_SYSTEM_PROMPT,
)
from src.agents.schemas import TripRequest, trip_from_state
from src.clients.llm import get_llm
from src.graph.state import TravelState


def _day_instruction(trip: TripRequest) -> str:
    if trip.duration_days:
        return f"exactly {trip.duration_days} days (Day 1 to Day {trip.duration_days})"

    return "every day of the trip"


def _budget_instruction(trip: TripRequest) -> str:
    if trip.budget_amount:
        return (
            f"in {trip.budget_currency or 'the same currency as the budget'}, "
            f"and keep it at or under the {trip.budget_label()} budget"
        )

    return "in the local or the traveller's currency"


def build_itinerary_prompt(state: TravelState, revision_feedback: str = "") -> str:
    trip = trip_from_state(state)

    return ITINERARY_AGENT_PROMPT.format(
        user_query=state["user_query"],
        trip_brief=trip.brief(),
        flight_results=state["flight_results"],
        hotel_results=state["hotel_results"],
        weather_results=state["weather_results"],
        day_instruction=_day_instruction(trip),
        budget_instruction=_budget_instruction(trip),
        revision_feedback=revision_feedback,
    )


def is_revision(state: TravelState) -> bool:
    """True when the critic has rejected the current draft."""

    critique = state.get("critique") or {}

    return bool(critique) and not critique.get("passed", True) and bool(state.get("itinerary"))


def itinerary_agent(state: TravelState):
    revision = state.get("revision_count", 0)
    feedback = ""

    if is_revision(state):
        revision += 1
        feedback = ITINERARY_REVISION_NOTE.format(
            revision=revision,
            feedback=state["critique"].get("feedback", ""),
            previous_itinerary=state["itinerary"],
        )

    response = get_llm().invoke([
        SystemMessage(content=ITINERARY_SYSTEM_PROMPT),
        HumanMessage(content=build_itinerary_prompt(state, revision_feedback=feedback)),
    ])

    return {
        "itinerary": response.content,
        "revision_count": revision,
        "messages": [response],
        "llm_calls": 1,
    }
