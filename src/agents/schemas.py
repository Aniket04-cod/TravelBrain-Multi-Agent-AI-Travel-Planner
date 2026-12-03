"""Typed contracts that flow between the agents."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

BudgetTier = Literal["budget", "mid-range", "luxury"]


class TripRequest(BaseModel):
    """
    The constraints the user actually asked for.

    Extracted once by the intake agent so every downstream agent (and the
    critic) works from the same structured facts instead of re-reading the
    free-text query and guessing.
    """

    destination: str | None = Field(
        default=None,
        description="Destination city or country, e.g. 'Tokyo' or 'Japan'.",
    )
    origin: str | None = Field(
        default=None,
        description="Where the traveller departs from, if stated.",
    )
    duration_days: int | None = Field(
        default=None,
        ge=1,
        le=60,
        description="Trip length in days. '5 nights' means 6 days.",
    )
    travel_dates: str | None = Field(
        default=None,
        description="Dates or month as the user phrased them, e.g. 'April' or '10-15 July'.",
    )
    travelers: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Number of people travelling.",
    )
    budget_amount: float | None = Field(
        default=None,
        gt=0,
        description="Total trip budget as a number, if the user gave one.",
    )
    budget_currency: str | None = Field(
        default=None,
        description="ISO 4217 code for budget_amount, e.g. 'USD', 'INR', 'EUR'.",
    )
    budget_tier: BudgetTier | None = Field(
        default=None,
        description="Spending style if stated: budget, mid-range or luxury.",
    )
    interests: list[str] = Field(
        default_factory=list,
        description="Things the traveller wants to do, e.g. ['food', 'museums'].",
    )

    @field_validator("budget_currency")
    @classmethod
    def _upper_currency(cls, value: str | None) -> str | None:
        return value.strip().upper() if value else value

    @field_validator("destination", "origin", "travel_dates")
    @classmethod
    def _blank_is_none(cls, value: str | None) -> str | None:
        if value is None:
            return None

        value = value.strip()

        return None if value.lower() in ("", "none", "null", "unknown", "n/a") else value

    @field_validator("interests")
    @classmethod
    def _clean_interests(cls, value: list[str]) -> list[str]:
        seen: list[str] = []

        for item in value:
            item = item.strip().lower()
            if item and item not in seen:
                seen.append(item)

        return seen

    # -------------------------
    # Presentation helpers
    # -------------------------

    def budget_label(self) -> str | None:
        if self.budget_amount is None:
            return None

        amount = f"{self.budget_amount:,.0f}"

        return f"{amount} {self.budget_currency}" if self.budget_currency else amount

    def brief(self) -> str:
        """Compact, prompt-ready description of the constraints."""

        lines = [
            ("Destination", self.destination),
            ("Departing from", self.origin),
            ("Length", f"{self.duration_days} days" if self.duration_days else None),
            ("When", self.travel_dates),
            ("Travellers", str(self.travelers) if self.travelers else None),
            ("Total budget", self.budget_label()),
            ("Style", self.budget_tier),
            ("Interests", ", ".join(self.interests) if self.interests else None),
        ]

        known = [f"- {label}: {value}" for label, value in lines if value]

        return "\n".join(known) if known else "- No structured constraints identified."

    def summary(self) -> str:
        """One line for logs and the progress feed."""

        parts = [
            self.destination or "unknown destination",
            f"{self.duration_days}d" if self.duration_days else None,
            f"{self.travelers} pax" if self.travelers else None,
            self.budget_label(),
            self.budget_tier,
        ]

        return " · ".join(part for part in parts if part)


def trip_from_state(state: dict) -> TripRequest:
    """The intake agent's TripRequest, or an empty one if intake never ran."""

    try:
        return TripRequest.model_validate(state.get("trip") or {})
    except Exception:
        return TripRequest()
