"""Fetches current weather and forecast for the extracted destination."""

import logging

from langchain_core.messages import AIMessage

from src.agents.prompts import WEATHER_RESULTS_TEMPLATE
from src.graph.state import TravelState
from src.agents.destination import extract_destination
from src.mcp_servers.local import forecast_mcp_search, weather_mcp_search
from src.utils.async_utils import run_async

logger = logging.getLogger(__name__)


def weather_agent(state: TravelState):
    try:
        city = extract_destination(state["user_query"])

        weather_data = run_async(weather_mcp_search(city))
        forecast_data = run_async(forecast_mcp_search(city))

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
        # extract_destination is one LLM call (zero on a cache hit, but we
        # count the worst case so the number is an upper bound on spend).
        "llm_calls": 1,
        "agent_errors": errors,
    }
