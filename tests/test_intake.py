from src.agents.intake_agent import intake_agent


def test_intake_uses_structured_output_and_parser(fake_llm):
    fake_llm.structured = {
        "TripRequest": {"destination": "Tokyo", "duration_days": 6, "interests": ["Food", "anime"]}
    }

    update = intake_agent({"user_query": "7 day trip to Tokyo from Dhaka, $2,500"})

    trip = update["trip"]
    assert trip["destination"] == "Tokyo"
    assert trip["duration_days"] == 7          # typed number beats the model
    assert trip["budget_amount"] == 2500
    assert trip["budget_currency"] == "USD"
    assert trip["origin"] == "Dhaka"           # filled in by the parser
    assert trip["interests"] == ["food", "anime"]
    assert update["llm_calls"] == 1
    assert update["agent_errors"] == []


def test_intake_falls_back_to_parser_when_llm_fails(fake_llm):
    fake_llm.structured = {"TripRequest": RuntimeError("tool calling unsupported")}

    update = intake_agent({"user_query": "5 nights in Bali for 2 people"})

    assert update["trip"]["destination"] == "Bali"
    assert update["trip"]["duration_days"] == 6
    assert update["agent_errors"][0].startswith("intake_agent:")


def test_intake_merges_follow_up_into_thread_trip(fake_llm):
    fake_llm.structured = {"TripRequest": {"duration_days": 3}}

    previous = {"destination": "Rome", "duration_days": 7, "budget_amount": 900, "budget_currency": "EUR"}
    update = intake_agent({"user_query": "make it 3 days", "trip": previous})

    assert update["trip"]["destination"] == "Rome"
    assert update["trip"]["duration_days"] == 3
    assert update["trip"]["budget_amount"] == 900
