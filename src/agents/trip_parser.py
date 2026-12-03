"""
Deterministic trip parsing.

Used in two ways by the intake agent:

* as a cross-check on the LLM's structured output - numbers the user typed
  ("7 days", "$2,000") are parsed exactly here and win over the model's
  reading of them;
* as the whole answer when the LLM call fails, so a model outage degrades
  the plan's precision instead of failing the request.
"""

import re

from src.agents.schemas import TripRequest

MONTHS = (
    "january february march april may june july august september october "
    "november december jan feb mar apr jun jul aug sep sept oct nov dec"
).split()

# Words that follow "to"/"from"/"in" but are not places.
NOT_PLACES = set(MONTHS) | {
    "the", "a", "an", "my", "our", "go", "visit", "see", "travel", "plan",
    "summer", "winter", "spring", "autumn", "fall", "monsoon", "christmas",
    "weekend", "budget", "luxury", "explore",
}

CURRENCY_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR", "¥": "JPY"}

CURRENCY_WORDS = {
    "usd": "USD", "dollars": "USD", "dollar": "USD", "bucks": "USD",
    "eur": "EUR", "euro": "EUR", "euros": "EUR",
    "gbp": "GBP", "pounds": "GBP", "pound": "GBP",
    "inr": "INR", "rs": "INR", "rs.": "INR", "rupees": "INR", "rupee": "INR",
    "jpy": "JPY", "yen": "JPY",
    "aud": "AUD", "cad": "CAD", "sgd": "SGD", "aed": "AED", "bdt": "BDT",
}

MULTIPLIERS = {"k": 1_000, "lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "l": 100_000, "m": 1_000_000}

_NUMBER = r"(\d[\d,]*(?:\.\d+)?)"
_MULT = r"\s*(k|lakhs?|lac|l|m)?\b"

_SYMBOL_AMOUNT = re.compile(r"([$€£₹¥])\s?" + _NUMBER + _MULT, re.IGNORECASE)
_WORD_BEFORE = re.compile(
    r"\b(usd|eur|gbp|inr|jpy|aud|cad|sgd|aed|bdt|rs\.?)\s?" + _NUMBER + _MULT, re.IGNORECASE
)
_WORD_AFTER = re.compile(
    _NUMBER + _MULT + r"\s*(usd|eur|gbp|inr|jpy|aud|cad|sgd|aed|bdt|dollars?|bucks|euros?|pounds?|rupees?|yen)\b",
    re.IGNORECASE,
)

_PLACE = r"([A-Z][a-zA-Z\-']+(?:\s+[A-Z][a-zA-Z\-']+){0,2})"


def _to_amount(number: str, multiplier: str | None) -> float:
    value = float(number.replace(",", ""))

    if multiplier:
        value *= MULTIPLIERS.get(multiplier.lower(), 1)

    return value


def parse_budget(text: str) -> tuple[float | None, str | None]:
    """Largest currency amount in the text, as (amount, ISO code)."""

    found: list[tuple[float, str]] = []

    for symbol, number, mult in _SYMBOL_AMOUNT.findall(text):
        found.append((_to_amount(number, mult), CURRENCY_SYMBOLS[symbol]))

    for code, number, mult in _WORD_BEFORE.findall(text):
        found.append((_to_amount(number, mult), CURRENCY_WORDS[code.lower()]))

    for number, mult, word in _WORD_AFTER.findall(text):
        found.append((_to_amount(number, mult), CURRENCY_WORDS[word.lower()]))

    if not found:
        return None, None

    amount, currency = max(found, key=lambda item: item[0])

    return amount, currency


NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fourteen": 14,
}

_NUMBER_WORD = re.compile(r"\b(" + "|".join(NUMBER_WORDS) + r")\b(?=[\s-]+(?:days?|nights?|weeks?|people|persons|adults|friends|travell?ers))")


def _words_to_digits(text: str) -> str:
    """'two weeks' -> '2 weeks', only where a unit follows the word."""

    return _NUMBER_WORD.sub(lambda m: str(NUMBER_WORDS[m.group(1)]), text.lower())


def parse_duration(text: str) -> int | None:
    lowered = _words_to_digits(text)

    match = re.search(r"\b(\d{1,2})\s*[- ]?\s*(?:days?|d)\b", lowered)
    if match:
        return int(match.group(1))

    match = re.search(r"\b(\d{1,2})\s*[- ]?\s*nights?\b", lowered)
    if match:
        return int(match.group(1)) + 1

    match = re.search(r"\b(\d)\s*[- ]?\s*weeks?\b", lowered)
    if match:
        return int(match.group(1)) * 7

    if re.search(r"\b(a|one)\s+week\b", lowered):
        return 7

    if re.search(r"\b(a|one)\s+fortnight\b|\bfortnight\b", lowered):
        return 14

    if "weekend" in lowered:
        return 2

    return None


def parse_travelers(text: str) -> int | None:
    lowered = _words_to_digits(text)

    match = re.search(
        r"\b(\d{1,2})\s*(?:people|persons|travell?ers|adults|friends|of us|pax)\b", lowered
    )
    if match:
        return int(match.group(1))

    match = re.search(r"\bfamily of (\d{1,2})\b", lowered)
    if match:
        return int(match.group(1))

    if re.search(r"\b(couple|honeymoon|my (wife|husband|partner|girlfriend|boyfriend))\b", lowered):
        return 2

    if re.search(r"\b(solo|alone|by myself)\b", lowered):
        return 1

    return None


def parse_tier(text: str) -> str | None:
    lowered = text.lower()

    if re.search(r"\b(luxury|luxurious|5[- ]star|five[- ]star|premium)\b", lowered):
        return "luxury"

    if re.search(r"\b(mid[- ]?range|moderate|mid[- ]budget|comfortable)\b", lowered):
        return "mid-range"

    # "budget" alone is usually the noun ("budget $3,000"), so only count it
    # as a spending style in phrases that clearly mean "cheap".
    if re.search(
        r"\b(on a (tight |shoestring )?budget|budget[- ](trip|travel|friendly|hotels?|stays?|style)"
        r"|cheap|backpack\w*|low[- ]cost|affordable|shoestring)\b",
        lowered,
    ):
        return "budget"

    return None


def _place_after(keyword_pattern: str, text: str) -> str | None:
    for match in re.finditer(keyword_pattern + r"\s+" + _PLACE, text):
        words = match.group(1).split()

        # Trim trailing non-place words ("Paris In", "Goa For").
        while words and words[-1].lower() in NOT_PLACES | {"in", "for", "on", "with", "from", "to"}:
            words.pop()

        if words and words[0].lower() not in NOT_PLACES:
            return " ".join(words)

    return None


def parse_places(text: str) -> tuple[str | None, str | None]:
    """(destination, origin) from capitalised words after to/in and from."""

    origin = _place_after(r"\bfrom", text)
    destination = _place_after(r"\b(?:to|in|visit|visiting|explore|around)", text)

    if destination and origin and destination == origin:
        destination = None

    return destination, origin


def parse_month(text: str) -> str | None:
    match = re.search(r"\b(" + "|".join(MONTHS[:12]) + r")\b", text.lower())

    return match.group(1).capitalize() if match else None


def parse_trip_heuristically(text: str) -> TripRequest:
    destination, origin = parse_places(text)
    amount, currency = parse_budget(text)

    return TripRequest(
        destination=destination,
        origin=origin,
        duration_days=parse_duration(text),
        travel_dates=parse_month(text),
        travelers=parse_travelers(text),
        budget_amount=amount,
        budget_currency=currency,
        budget_tier=parse_tier(text),
    )


# =========================
# Combining sources
# =========================

# Fields the user types as literal numbers. The regex reading is exact, so it
# overrides the model whenever it found something.
EXACT_FIELDS = ("duration_days", "travelers", "budget_amount", "budget_currency")


def reconcile(llm_trip: TripRequest, parsed: TripRequest) -> TripRequest:
    """LLM output, with exact numeric fields taken from the parser when present."""

    data = llm_trip.model_dump()

    for field in EXACT_FIELDS:
        value = getattr(parsed, field)
        if value is not None:
            data[field] = value

    for field, value in parsed.model_dump().items():
        if data.get(field) in (None, []) and value not in (None, []):
            data[field] = value

    return TripRequest.model_validate(data)


def merge_follow_up(previous: TripRequest | None, current: TripRequest) -> TripRequest:
    """
    Fold a follow-up message into the trip already on the thread.

    "Make it 5 days instead" keeps the destination, budget and so on from
    the first message. Naming a different destination starts a new trip.
    """

    if previous is None:
        return current

    if (
        current.destination
        and previous.destination
        and current.destination.strip().lower() != previous.destination.strip().lower()
    ):
        return current

    data = previous.model_dump()

    for field, value in current.model_dump().items():
        if field == "interests":
            data["interests"] = [*previous.interests, *value]
        elif value is not None:
            data[field] = value

    return TripRequest.model_validate(data)
