"""Each research agent must degrade to a readable note, never raise."""

from src.agents.flight_agent import flight_agent
from src.agents.hotel_agent import hotel_agent
from src.agents.weather_agent import weather_agent

STATE = {"user_query": "5 days in Paris from Delhi", "trip": {"destination": "Paris"}}


def test_hotel_agent_happy_path(fake_tools):
    update = hotel_agent(STATE)

    assert "Hotel Lumiere" in str(update["hotel_results"])
    assert update["agent_errors"] == []
    assert update["llm_calls"] == 0


def test_hotel_agent_survives_search_outage(fake_tools):
    fake_tools["tavily"] = RuntimeError("tavily 503")

    update = hotel_agent(STATE)

    assert "unavailable" in update["hotel_results"]
    assert update["agent_errors"] == ["hotel_agent: tavily 503"]


def test_weather_agent_uses_intake_destination_without_llm(fake_tools, fake_llm):
    update = weather_agent(STATE)

    assert "light rain" in update["weather_results"]
    assert update["llm_calls"] == 0
    assert fake_llm.calls == []


def test_weather_agent_skips_cleanly_without_destination(fake_tools):
    update = weather_agent({"user_query": "make it cheaper", "trip": {}})

    assert "no destination" in update["weather_results"]


def test_weather_agent_survives_api_outage(fake_tools, fake_llm):
    fake_tools["weather"] = RuntimeError("openweather down")

    update = weather_agent(STATE)

    assert "unavailable" in update["weather_results"]
    assert update["agent_errors"][0].startswith("weather_agent:")


def test_flight_agent_counts_its_llm_call(fake_tools, fake_llm):
    fake_llm.responder = lambda messages: "Fly DEL -> CDG with Air France"

    update = flight_agent(STATE)

    assert update["flight_results"] == "Fly DEL -> CDG with Air France"
    assert update["llm_calls"] == 1
    assert update["agent_errors"] == []


def test_flight_agent_survives_aviation_outage(fake_tools, fake_llm):
    fake_tools["aviation"] = RuntimeError("quota exceeded")

    update = flight_agent(STATE)

    assert "unavailable" in update["flight_results"]
    assert update["llm_calls"] == 0
