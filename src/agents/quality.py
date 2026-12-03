"""
Deterministic quality checks for a drafted itinerary.

These are rules, not an LLM opinion: they are cheap, reproducible and can
run on every request. The critic agent uses them to decide whether the
itinerary goes back for a rewrite, and the offline eval harness uses the
same functions to score runs.
"""

import re

from pydantic import BaseModel

from src.agents.schemas import TripRequest
from src.agents.trip_parser import parse_budget

_DAY_HEADING = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*)?\s*Day\s+(\d{1,2})\b",
    re.IGNORECASE | re.MULTILINE,
)
_TOTAL_LINE = re.compile(r"^.*\btotal\b.*$", re.IGNORECASE | re.MULTILINE)

_BAD_WEATHER = re.compile(r"\b(rain|shower|storm|thunder|snow|drizzle)\w*", re.IGNORECASE)
_WEATHER_PLAN = re.compile(
    r"\b(indoors?|umbrellas?|rain\w*|museums?|galler(y|ies)|covered|backup|weather permitting|waterproof)\b",
    re.IGNORECASE,
)


class Check(BaseModel):
    name: str
    passed: bool
    detail: str
    # Blocking checks trigger a rewrite; advisory ones are only reported.
    blocking: bool = True


class QualityReport(BaseModel):
    checks: list[Check]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks if check.blocking)

    @property
    def score(self) -> float:
        if not self.checks:
            return 1.0

        return round(sum(check.passed for check in self.checks) / len(self.checks), 3)

    def failures(self, blocking_only: bool = True) -> list[Check]:
        return [
            check for check in self.checks
            if not check.passed and (check.blocking or not blocking_only)
        ]

    def feedback(self) -> str:
        """Instructions for the itinerary agent's next draft."""

        return "\n".join(f"- {check.detail}" for check in self.failures())

    def as_dict(self) -> dict:
        return {
            "passed": self.passed,
            "score": self.score,
            "checks": [check.model_dump() for check in self.checks],
        }


# =========================
# Extractors
# =========================


def day_numbers(itinerary: str) -> list[int]:
    """Distinct 'Day N' headings, in order of first appearance."""

    seen: list[int] = []

    for match in _DAY_HEADING.finditer(itinerary or ""):
        number = int(match.group(1))
        if number not in seen:
            seen.append(number)

    return seen


def stated_total(itinerary: str) -> tuple[float | None, str | None]:
    """The cost on the last line that mentions a total, as (amount, currency)."""

    for line in reversed(_TOTAL_LINE.findall(itinerary or "")):
        amount, currency = parse_budget(line)
        if amount is not None:
            return amount, currency

    return None, None


# =========================
# Checks
# =========================


def check_day_coverage(itinerary: str, trip: TripRequest) -> Check:
    days = day_numbers(itinerary)

    if not trip.duration_days:
        return Check(
            name="day_by_day",
            passed=bool(days),
            detail=(
                f"Itinerary is organised into {len(days)} day(s)."
                if days else
                "Organise the itinerary under '### Day N: <title>' headings."
            ),
        )

    expected = list(range(1, trip.duration_days + 1))

    if sorted(days) == expected:
        return Check(name="day_coverage", passed=True, detail=f"Covers all {trip.duration_days} days.")

    missing = sorted(set(expected) - set(days))
    extra = sorted(set(days) - set(expected))

    problems = []
    if missing:
        problems.append(f"missing Day {', '.join(map(str, missing))}")
    if extra:
        problems.append(f"has extra Day {', '.join(map(str, extra))}")

    return Check(
        name="day_coverage",
        passed=False,
        detail=(
            f"The user asked for {trip.duration_days} days but the itinerary "
            f"{' and '.join(problems)}. Write exactly Day 1 to Day {trip.duration_days}."
        ),
    )


def check_budget(itinerary: str, trip: TripRequest, tolerance: float) -> Check | None:
    if not trip.budget_amount:
        return None

    total, currency = stated_total(itinerary)
    budget = trip.budget_label()

    if total is None:
        return Check(
            name="budget",
            passed=False,
            detail=(
                f"Add a final 'Total estimated cost: <amount> {trip.budget_currency or '<currency>'}' "
                f"line so it can be compared with the {budget} budget."
            ),
        )

    if trip.budget_currency and currency and currency != trip.budget_currency:
        return Check(
            name="budget",
            passed=False,
            detail=f"The total is in {currency} but the budget is {budget}. State the total in {trip.budget_currency}.",
        )

    limit = trip.budget_amount * (1 + tolerance)

    if total > limit:
        over = (total / trip.budget_amount - 1) * 100
        return Check(
            name="budget",
            passed=False,
            detail=(
                f"The total of {total:,.0f} is {over:.0f}% over the {budget} budget. "
                "Choose cheaper hotels, transport or activities so the total fits."
            ),
        )

    return Check(name="budget", passed=True, detail=f"Total {total:,.0f} fits the {budget} budget.")


def check_destination(itinerary: str, trip: TripRequest) -> Check | None:
    if not trip.destination:
        return None

    # Any significant word of the destination counts ("New York City" -> "York").
    words = [word for word in re.split(r"[\s,]+", trip.destination) if len(word) > 2]
    mentioned = any(re.search(rf"\b{re.escape(word)}\b", itinerary or "", re.IGNORECASE) for word in words)

    return Check(
        name="destination",
        passed=mentioned,
        detail=(
            f"Plan is about {trip.destination}."
            if mentioned else
            f"The itinerary never mentions {trip.destination}; make sure it plans that destination."
        ),
    )


def check_weather_awareness(itinerary: str, weather_results: str) -> Check | None:
    if not weather_results or "unavailable" in weather_results.lower():
        return None

    if not _BAD_WEATHER.search(weather_results):
        return None

    planned = bool(_WEATHER_PLAN.search(itinerary or ""))

    return Check(
        name="weather_awareness",
        passed=planned,
        blocking=False,
        detail=(
            "Itinerary accounts for the forecast rain/storms."
            if planned else
            "The forecast shows rain or storms but the itinerary has no indoor or backup options."
        ),
    )


def evaluate_itinerary(
    itinerary: str,
    trip: TripRequest,
    weather_results: str = "",
    budget_tolerance: float = 0.05,
) -> QualityReport:
    checks = [
        check_day_coverage(itinerary, trip),
        check_budget(itinerary, trip, budget_tolerance),
        check_destination(itinerary, trip),
        check_weather_awareness(itinerary, weather_results),
    ]

    return QualityReport(checks=[check for check in checks if check is not None])
