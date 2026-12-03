from src.agents.quality import (
    day_numbers,
    evaluate_itinerary,
    stated_total,
)
from src.agents.schemas import TripRequest

GOOD = """
## Rome in three days
### Day 1: Ancient Rome
Colosseum and Forum.
### Day 2: Vatican
Museums (great if it rains).
**Day 3** - Trastevere
Total estimated cost: €950
"""

TRIP = TripRequest(destination="Rome", duration_days=3, budget_amount=1000, budget_currency="EUR")


def test_day_numbers_accepts_heading_styles():
    assert day_numbers(GOOD) == [1, 2, 3]


def test_stated_total_reads_the_last_total_line():
    text = "Hotel subtotal: €300\nTotal estimated cost: 1,250 EUR"
    assert stated_total(text) == (1250, "EUR")


def test_good_itinerary_passes():
    report = evaluate_itinerary(GOOD, TRIP, weather_results="light rain expected")

    assert report.passed
    assert report.score == 1.0


def test_missing_and_extra_days_are_reported():
    text = GOOD.replace("**Day 3**", "### Day 5")

    report = evaluate_itinerary(text, TRIP)
    detail = report.failures()[0].detail

    assert not report.passed
    assert "missing Day 3" in detail
    assert "extra Day 5" in detail


def test_over_budget_is_blocking():
    report = evaluate_itinerary(GOOD.replace("€950", "€1,400"), TRIP)

    assert not report.passed
    assert "40% over" in report.feedback()


def test_small_overrun_within_tolerance_passes():
    report = evaluate_itinerary(GOOD.replace("€950", "€1,030"), TRIP, budget_tolerance=0.05)

    assert report.passed


def test_currency_mismatch_is_flagged():
    report = evaluate_itinerary(GOOD.replace("€950", "$950"), TRIP)

    assert "in USD but the budget is" in report.feedback()


def test_missing_total_is_flagged_only_when_there_is_a_budget():
    text = GOOD.replace("Total estimated cost: €950", "")

    assert not evaluate_itinerary(text, TRIP).passed
    assert evaluate_itinerary(text, TRIP.model_copy(update={"budget_amount": None})).passed


def test_weather_check_is_advisory():
    text = GOOD.replace("Museums (great if it rains).", "St Peter's Square.")

    report = evaluate_itinerary(text, TRIP, weather_results="heavy rain and thunderstorms")

    assert report.passed  # advisory only
    assert report.score < 1.0
    assert report.failures(blocking_only=False)[0].name == "weather_awareness"


def test_no_constraints_still_requires_day_structure():
    assert not evaluate_itinerary("Just go and have fun.", TripRequest()).passed
