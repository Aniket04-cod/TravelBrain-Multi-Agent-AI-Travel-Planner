import pytest

from src.agents.schemas import TripRequest
from src.agents.trip_parser import (
    merge_follow_up,
    parse_budget,
    parse_duration,
    parse_tier,
    parse_travelers,
    parse_trip_heuristically,
    reconcile,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("7 day trip", 7),
        ("a 10-day tour", 10),
        ("5 nights in Bali", 6),
        ("2 weeks in Peru", 14),
        ("Two weeks in Kyoto", 14),
        ("three-day break", 3),
        ("a week in Rome", 7),
        ("weekend in Goa", 2),
        ("trip to Rome", None),
    ],
)
def test_parse_duration(text, expected):
    assert parse_duration(text) == expected


@pytest.mark.parametrize(
    "text, amount, currency",
    [
        ("budget $3,000", 3000, "USD"),
        ("under Rs 40k", 40000, "INR"),
        ("1.5 lakh INR total", 150000, "INR"),
        ("about €1200 or EUR 900", 1200, "EUR"),
        ("2000 dollars", 2000, "USD"),
        ("no money mentioned", None, None),
    ],
)
def test_parse_budget(text, amount, currency):
    assert parse_budget(text) == (amount, currency)


def test_parse_travelers():
    assert parse_travelers("4 friends") == 4
    assert parse_travelers("family of 5") == 5
    assert parse_travelers("three friends") == 3
    assert parse_travelers("our honeymoon") == 2
    assert parse_travelers("solo trip") == 1
    assert parse_travelers("a trip") is None


def test_parse_tier_ignores_budget_as_a_noun():
    assert parse_tier("budget $3,000") is None
    assert parse_tier("on a budget") == "budget"
    assert parse_tier("mid-range budget") == "mid-range"
    assert parse_tier("5-star resort") == "luxury"


def test_full_heuristic_parse():
    trip = parse_trip_heuristically("Plan a 7 day trip to Tokyo from Dhaka in April, mid-range budget")

    assert trip.destination == "Tokyo"
    assert trip.origin == "Dhaka"
    assert trip.duration_days == 7
    assert trip.travel_dates == "April"
    assert trip.budget_tier == "mid-range"


def test_reconcile_prefers_typed_numbers_over_the_model():
    llm = TripRequest(destination="Bali", duration_days=5, budget_amount=3, budget_currency="USD")
    parsed = parse_trip_heuristically("5 nights in Bali, budget $3,000")

    trip = reconcile(llm, parsed)

    assert trip.destination == "Bali"
    assert trip.duration_days == 6
    assert trip.budget_amount == 3000


def test_follow_up_refines_previous_trip():
    first = TripRequest(destination="Paris", duration_days=7, budget_amount=2000, budget_currency="EUR")

    refined = merge_follow_up(first, TripRequest(duration_days=5))

    assert refined.destination == "Paris"
    assert refined.duration_days == 5
    assert refined.budget_amount == 2000


def test_new_destination_starts_a_new_trip():
    first = TripRequest(destination="Paris", duration_days=7)

    fresh = merge_follow_up(first, TripRequest(destination="Rome"))

    assert fresh.destination == "Rome"
    assert fresh.duration_days is None


def test_brief_lists_only_known_fields():
    brief = TripRequest(destination="Rome", travelers=2).brief()

    assert "Destination: Rome" in brief
    assert "Travellers: 2" in brief
    assert "budget" not in brief.lower()
