"""Fetches current weather and forecast for the destination the intake agent found."""

import asyncio
import logging

from langchain_core.messages import AIMessage

from src.agents.prompts import WEATHER_RESULTS_TEMPLATE
from src.agents.schemas import trip_from_state
from src.graph.state import TravelState
from src.mcp_servers.local import forecast_mcp_search, weather_mcp_search
from src.utils.async_utils import run_async

logger = logging.getLogger(__name__)


async def _fetch(city: str):
    return await asyncio.gather(
        weather_mcp_search(city),
        forecast_mcp_search(city),
    )


def weather_agent(state: TravelState):
    # The destination comes from the intake agent, so this node no longer
    # spends its own LLM call re-extracting it from the query.
    city = trip_from_state(state).destination

    if not city:
        return {
            "weather_results": "Weather information unavailable: no destination identified.",
            "messages": [AIMessage(content="Weather skipped: no destination")],
            "llm_calls": 0,
            "agent_errors": ["weather_agent: no destination identified"],
        }

    try:
        # Independent calls to the same server: fetch them concurrently.
        weather_data, forecast_data = run_async(_fetch(city))

        weather_results = WEATHER_RESULTS_TEMPLATE.format(
            weather_data=weather_data,
            forecast_data=forecast_data,
        )
        errors = []

    except Exception as error:
        logger.warning("Weather lookup failed: %s", error)
        weather_results = f"Weather information unavailable: {error}"
        errors = [f"weather_agent: {error}"]

    return {
        "weather_results": weather_results,
        "messages": [
            AIMessage(content="Weather information fetched")
        ],
        "llm_calls": 0,
        "agent_errors": errors,
    }
