"""
Shared fixtures.

Nothing in the test suite talks to Groq, Tavily, AviationStack, OpenWeather,
Redis or PostgreSQL. The LLM is replaced by ``FakeChatModel`` and every MCP
call is patched at the agent module that imports it.
"""

import os
from collections.abc import Callable
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

# Make sure nothing a developer has in .env leaks into the tests.
os.environ["CACHE_ENABLED"] = "false"
os.environ.pop("REDIS_URL", None)


Responder = Callable[[list[BaseMessage]], str]


class FakeChatModel(BaseChatModel):
    """
    Deterministic chat model for tests.

    ``responder`` gets the message list and returns the reply text.
    ``structured`` maps a schema class name to the dict the model "returns"
    from ``with_structured_output``; a value that is an Exception is raised.
    """

    responder: Any = None
    structured: dict = {}
    calls: list = []

    @property
    def _llm_type(self) -> str:
        return "fake-travelbrain"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(messages)
        text = self.responder(messages) if self.responder else "ok"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def with_structured_output(self, schema, **kwargs):
        def _invoke(_input):
            self.calls.append(_input)
            value = self.structured.get(schema.__name__)

            if isinstance(value, Exception):
                raise value

            if value is None:
                raise ValueError(f"no structured fixture for {schema.__name__}")

            return schema.model_validate(value)

        return RunnableLambda(_invoke)


def prompt_text(messages) -> str:
    """Flatten whatever an agent sent to the model into one string."""

    if isinstance(messages, str):
        return messages

    return "\n".join(getattr(m, "content", str(m)) for m in messages)


# Every module that does ``from src.clients.llm import get_llm``.
LLM_MODULES = [
    "src.agents.destination",
    "src.agents.flight_agent",
    "src.agents.intake_agent",
    "src.agents.itinerary_agent",
    "src.agents.final_agent",
]


@pytest.fixture
def fake_llm(monkeypatch):
    """Install a FakeChatModel everywhere the agents look for the LLM."""

    import importlib

    model = FakeChatModel(responder=lambda messages: "ok", structured={}, calls=[])

    for name in LLM_MODULES:
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError:
            continue

        if hasattr(module, "get_llm"):
            monkeypatch.setattr(module, "get_llm", lambda: model)

    return model


@pytest.fixture
def fake_tools(monkeypatch):
    """
    Patch every MCP call with canned async results. Returns a dict the test
    can mutate to make a tool fail (set the value to an Exception).
    """

    results = {
        "aviation": "airports: CDG, DEL | airlines: Air France, Air India",
        "tavily": "Hotel Lumiere, Paris - from EUR 120/night",
        "weather": {"city": "Paris", "temperature_c": 18, "condition": "light rain"},
        "forecast": {"city": "Paris", "forecast": [{"weather": "rain"}]},
    }

    def make(key):
        async def _call(*args, **kwargs):
            value = results[key]
            if isinstance(value, Exception):
                raise value
            return value
        return _call

    import importlib

    # importlib, not "import x as y": src.agents re-exports functions that
    # share their module's name, which would shadow the submodules.
    flight = importlib.import_module("src.agents.flight_agent")
    hotel = importlib.import_module("src.agents.hotel_agent")
    weather = importlib.import_module("src.agents.weather_agent")

    monkeypatch.setattr(flight, "aviation_mcp_call", make("aviation"))
    monkeypatch.setattr(hotel, "tavily_mcp_search", make("tavily"))
    monkeypatch.setattr(weather, "weather_mcp_search", make("weather"))
    monkeypatch.setattr(weather, "forecast_mcp_search", make("forecast"))

    return results
