"""Entry points the API layer calls to run one travel planning request."""

import time
import uuid
from collections.abc import Iterator

from src.agents.critic_agent import route_after_critic
from src.agents.schemas import TripRequest
from src.config.session import require
from src.graph.graph import get_travel_graph
from src.graph.state import initial_state


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _new_thread_id() -> str:
    return f"user_{uuid.uuid4().hex}"


def build_response(thread_id: str, result: dict) -> dict:
    """Shape the final graph state into the API payload."""

    return {
        "thread_id": thread_id,
        "answer": result["messages"][-1].content,
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "weather_results": result.get("weather_results", ""),
        "itinerary": result.get("itinerary", ""),
        "llm_calls": result.get("llm_calls", 0),
        "trip": result.get("trip", {}),
        "critique": result.get("critique", {}),
        "revisions": result.get("revision_count", 0),
        "agent_errors": result.get("agent_errors", []),
    }


def run_travel_agent(user_input: str, thread_id: str | None = None) -> dict:
    # Check everything up front so the caller learns about every missing key
    # at once, rather than one per failed attempt.
    # (DATABASE_URL is skipped automatically when CHECKPOINTER=memory.)
    require("GROQ_API_KEY", "DATABASE_URL")

    thread_id = thread_id or _new_thread_id()

    result = get_travel_graph().invoke(
        initial_state(user_input),
        config=_config(thread_id),
    )

    return build_response(thread_id, result)


# =========================
# Streaming
# =========================


def _describe(node: str, update: dict, revision_count: int) -> dict:
    """Turn one node's state update into a small, UI-friendly event."""

    event = {
        "type": "node",
        "node": node,
        "errors": update.get("agent_errors") or [],
        "llm_calls": update.get("llm_calls") or 0,
    }

    if node == "intake_agent" and update.get("trip"):
        trip = TripRequest.model_validate(update["trip"])
        event["trip"] = update["trip"]
        event["summary"] = trip.summary()

    elif node == "itinerary_agent":
        event["revision"] = update.get("revision_count", 0)

    elif node == "critic_agent":
        critique = update.get("critique") or {}
        event["critique"] = critique
        # Tell the client where the graph goes next, so it can show the
        # rewrite as it happens rather than guess.
        event["next"] = route_after_critic(
            {"critique": critique, "revision_count": revision_count}
        )

    return event


def stream_travel_agent(user_input: str, thread_id: str | None = None) -> Iterator[dict]:
    """
    Run the graph and yield progress events as each node finishes:

        {"type": "start",  "thread_id": ...}
        {"type": "node",   "node": "flight_agent", ...}   (one per node run)
        {"type": "result", ...same payload as run_travel_agent..., "elapsed_ms": ...}
    """

    require("GROQ_API_KEY", "DATABASE_URL")

    thread_id = thread_id or _new_thread_id()
    config = _config(thread_id)
    graph = get_travel_graph()
    started = time.monotonic()
    revision_count = 0

    yield {"type": "start", "thread_id": thread_id}

    for chunk in graph.stream(initial_state(user_input), config=config, stream_mode="updates"):
        for node, update in chunk.items():
            update = update or {}

            if node == "itinerary_agent":
                revision_count = update.get("revision_count", revision_count)

            yield _describe(node, update, revision_count)

    result = graph.get_state(config).values

    yield {
        "type": "result",
        **build_response(thread_id, result),
        "elapsed_ms": round((time.monotonic() - started) * 1000),
    }


if __name__ == "__main__":
    # Run with:  python -m src.graph.runner
    user_query = (
        "I want to plan a trip to Paris in July. "
        "Can you help me find flights, hotels, and an itinerary?"
    )

    output = run_travel_agent(user_query, thread_id="test_thread_001")
    print(output["answer"])
