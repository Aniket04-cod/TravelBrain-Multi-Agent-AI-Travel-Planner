"""
First node of the graph: turn the free-text request into a TripRequest.

Two readers run on every message - the LLM (structured output) and a
deterministic parser - and are reconciled so typed numbers are never
"rounded" by the model. A failed LLM call falls back to the parser alone.
"""

import logging
from datetime import date

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agents.destination import extract_destination
from src.agents.prompts import INTAKE_AGENT_PROMPT, INTAKE_SYSTEM_PROMPT
from src.agents.schemas import TripRequest
from src.agents.trip_parser import merge_follow_up, parse_trip_heuristically, reconcile
from src.clients.llm import get_llm
from src.graph.state import TravelState

logger = logging.getLogger(__name__)


def _previous_trip(state: TravelState) -> TripRequest | None:
    previous = state.get("trip")

    if not previous:
        return None

    try:
        return TripRequest.model_validate(previous)
    except Exception:
        return None


def understand_request(query: str) -> tuple[TripRequest, int, list[str]]:
    """Return (trip, llm_calls_made, errors) for one message."""

    parsed = parse_trip_heuristically(query)

    try:
        structured_llm = get_llm().with_structured_output(TripRequest)

        llm_trip = structured_llm.invoke([
            SystemMessage(content=INTAKE_SYSTEM_PROMPT),
            HumanMessage(content=INTAKE_AGENT_PROMPT.format(
                query=query,
                today=date.today().isoformat(),
            )),
        ])

        return reconcile(llm_trip, parsed), 1, []

    except Exception as error:
        logger.warning("Structured intake failed, using parser only: %s", error)
        errors = [f"intake_agent: structured extraction failed ({error})"]
        calls = 1

        if parsed.destination is None:
            try:
                parsed = parsed.model_copy(update={"destination": extract_destination(query)})
                calls += 1
            except Exception as fallback_error:
                errors.append(f"intake_agent: destination fallback failed ({fallback_error})")

        return parsed, calls, errors


def intake_agent(state: TravelState):
    trip, calls, errors = understand_request(state["user_query"])

    trip = merge_follow_up(_previous_trip(state), trip)

    return {
        "trip": trip.model_dump(),
        "messages": [AIMessage(content=f"Trip understood: {trip.summary()}")],
        "llm_calls": calls,
        "agent_errors": errors,
    }
