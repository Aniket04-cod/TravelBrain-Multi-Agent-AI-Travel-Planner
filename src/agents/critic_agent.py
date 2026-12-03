"""
Reviews the drafted itinerary against the user's constraints.

If a blocking check fails and revisions remain, the graph routes back to
the itinerary agent with the critic's feedback; otherwise it moves on to
the final agent, carrying any unresolved issues so the answer can be
upfront about them.
"""

from langchain_core.messages import AIMessage

from src.agents.quality import evaluate_itinerary
from src.agents.schemas import trip_from_state
from src.config.settings import BUDGET_TOLERANCE, MAX_ITINERARY_REVISIONS
from src.graph.state import TravelState

REVISE = "revise"
FINALIZE = "finalize"


def critic_agent(state: TravelState):
    report = evaluate_itinerary(
        state.get("itinerary", ""),
        trip_from_state(state),
        weather_results=state.get("weather_results", ""),
        budget_tolerance=BUDGET_TOLERANCE,
    )

    critique = {
        **report.as_dict(),
        "feedback": report.feedback(),
        "revision": state.get("revision_count", 0),
    }

    verdict = "passed" if report.passed else f"{len(report.failures())} issue(s)"

    return {
        "critique": critique,
        "messages": [AIMessage(content=f"Itinerary review: {verdict} (score {report.score})")],
        "llm_calls": 0,
    }


def route_after_critic(state: TravelState) -> str:
    critique = state.get("critique") or {}

    if critique.get("passed", True):
        return FINALIZE

    if state.get("revision_count", 0) >= MAX_ITINERARY_REVISIONS:
        return FINALIZE

    return REVISE
