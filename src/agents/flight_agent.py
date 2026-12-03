"""Turns the user query into concrete flight guidance using AviationStack MCP."""

import asyncio

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agents.prompts import FLIGHT_AGENT_PROMPT, FLIGHT_SYSTEM_PROMPT
from src.agents.schemas import trip_from_state
from src.clients.llm import get_llm
from src.config.settings import (
    AIRLINE_DATA_CHAR_LIMIT,
    AIRPORT_DATA_CHAR_LIMIT,
)
from src.graph.state import TravelState
from src.mcp_servers.local import aviation_mcp_call
from src.utils.async_utils import run_async, truncate


async def _fetch_reference_data():
    """Airports and airlines are independent lookups - fetch them together."""

    return await asyncio.gather(
        aviation_mcp_call("list_airports"),
        aviation_mcp_call("list_airlines"),
    )


def flight_agent(state: TravelState):
    query = state["user_query"]

    try:
        airports, airlines = run_async(_fetch_reference_data())

        prompt = FLIGHT_AGENT_PROMPT.format(
            query=query,
            trip_brief=trip_from_state(state).brief(),
            airport_data=truncate(airports, AIRPORT_DATA_CHAR_LIMIT),
            airline_data=truncate(airlines, AIRLINE_DATA_CHAR_LIMIT),
        )

        response = get_llm().invoke([
            SystemMessage(content=FLIGHT_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ])

        flight_data = response.content
        errors = []
        calls = 1

    except Exception as e:
        flight_data = f"Flight information unavailable: {str(e)}"
        errors = [f"flight_agent: {e}"]
        calls = 0

    return {
        "flight_results": flight_data,
        "messages": [
            AIMessage(content="Flight recommendations generated")
        ],
        "llm_calls": calls,
        "agent_errors": errors,
    }
