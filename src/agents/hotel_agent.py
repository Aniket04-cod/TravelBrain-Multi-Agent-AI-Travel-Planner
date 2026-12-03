"""Finds hotel options for the destination through the Tavily MCP server."""

import logging

from langchain_core.messages import AIMessage

from src.agents.prompts import HOTEL_SEARCH_QUERY
from src.graph.state import TravelState
from src.mcp_servers.remote import tavily_mcp_search
from src.utils.async_utils import run_async

logger = logging.getLogger(__name__)


def hotel_agent(state: TravelState):
    query = HOTEL_SEARCH_QUERY.format(user_query=state["user_query"])

    try:
        hotel_results = run_async(tavily_mcp_search(query))
        errors = []

    except Exception as error:
        # A search outage should cost us the hotel section, not the whole plan.
        logger.warning("Hotel search failed: %s", error)
        hotel_results = f"Hotel information unavailable: {error}"
        errors = [f"hotel_agent: {error}"]

    return {
        "hotel_results": hotel_results,
        "messages": [
            AIMessage(content="Hotel information fetched.")
        ],
        # No LLM call happens here - this is a pure tool call.
        "llm_calls": 0,
        "agent_errors": errors,
    }
