"""Formats everything the other agents produced into the user-facing answer."""

from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.prompts import (
    FINAL_AGENT_PROMPT,
    FINAL_SYSTEM_PROMPT,
    QUALITY_NOTES_TEMPLATE,
)
from src.agents.schemas import trip_from_state
from src.clients.llm import get_llm
from src.graph.state import TravelState


def quality_notes(state: TravelState) -> str:
    """Unresolved critic findings, so the answer can be honest about them."""

    critique = state.get("critique") or {}
    unresolved = [check for check in critique.get("checks", []) if not check["passed"]]

    if not unresolved:
        return ""

    return QUALITY_NOTES_TEMPLATE.format(
        score=critique.get("score"),
        lines="\n".join(f"- {check['detail']}" for check in unresolved),
    )


def final_agent(state: TravelState):
    prompt = FINAL_AGENT_PROMPT.format(
        user_query=state["user_query"],
        trip_brief=trip_from_state(state).brief(),
        flight_results=state["flight_results"],
        hotel_results=state["hotel_results"],
        weather_results=state["weather_results"],
        itinerary=state["itinerary"],
        quality_notes=quality_notes(state),
    )

    response = get_llm().invoke([
        SystemMessage(content=FINAL_SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ])

    return {
        "messages": [response],
        "llm_calls": 1,
    }
