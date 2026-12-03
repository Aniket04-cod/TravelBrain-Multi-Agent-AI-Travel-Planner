"""Every prompt template used by the travel agents."""

FLIGHT_SYSTEM_PROMPT = "You are an expert travel flight planner."

FLIGHT_AGENT_PROMPT = """
You are a travel flight expert.

User Query:
{query}

Trip constraints (already extracted - treat these as authoritative):
{trip_brief}

Airport Information:
{airport_data}

Airline Information:
{airline_data}

Generate:

1. Likely departure airport
2. Likely arrival airport
3. Airlines serving this route
4. Typical flight duration
5. Estimated airfare range
6. Peak season pricing warning
7. Booking advice

Return concise travel guidance.
"""


ITINERARY_SYSTEM_PROMPT = "You are an expert travel planner."

ITINERARY_AGENT_PROMPT = """
Create a complete travel itinerary.

User Query:
{user_query}

Trip constraints (authoritative - the plan must satisfy all of them):
{trip_brief}

Flight Results:
{flight_results}

Hotel Results:
{hotel_results}

Weather Results:
{weather_results}

Make the itinerary practical, budget-aware, and easy to follow.

Output contract (an automated reviewer checks this):
- One heading per day, written exactly as "### Day N: <title>", covering
  {day_instruction}.
- Finish with a single line "Total estimated cost: <amount> <currency>"
  {budget_instruction}.
{revision_feedback}"""


FINAL_SYSTEM_PROMPT = "You are a professional AI travel booking assistant."

FINAL_AGENT_PROMPT = """
Generate the final travel response for the user.

User Request:
{user_query}

Trip constraints:
{trip_brief}

Flights:
{flight_results}

Hotels:
{hotel_results}

Weather:
{weather_results}

Itinerary:
{itinerary}
{quality_notes}
Format the final answer beautifully using these sections:

1. Trip Summary
2. Flight Information
3. Hotel Suggestions
4. Weather Information
5. Day-by-Day Itinerary
6. Estimated Budget
7. Final Recommendations


Important:
- Be clear and practical.
- Mention that live flight API may not provide ticket prices if pricing is unavailable.
- Include weather-based travel advice.
- Keep the response useful for real travel planning.
- Keep the itinerary's "### Day N" headings and its "Total estimated cost"
  figure unchanged - they were already checked against the constraints.
- If any section above says it is unavailable, say so plainly instead of
  inventing data for it.
- If the automated review lists unresolved issues, mention them briefly in
  Final Recommendations rather than hiding them.
"""


HOTEL_SEARCH_QUERY = "Best hotels for {user_query}"

# Used instead of the raw query once the destination is known: a targeted
# search returns far more relevant hotels than the whole chat message.
HOTEL_TARGETED_QUERY = "Best {tier}hotels in {destination}{when}{party}"


WEATHER_RESULTS_TEMPLATE = """
        Current Weather:
        {weather_data}

        Forecast:
        {forecast_data}
        """


DESTINATION_EXTRACTION_PROMPT = """
    Extract only the destination city or country.

    Query:
    {query}

    Return only destination name.
    """


INTAKE_SYSTEM_PROMPT = (
    "You extract structured travel constraints from a user's message. "
    "Only record what the user actually said or clearly implied; leave a "
    "field empty rather than guessing."
)

INTAKE_AGENT_PROMPT = """
Today's date: {today}

User message:
{query}

Extract the trip constraints. Notes:
- "5 nights" means duration_days = 6; "a week" means 7.
- budget_amount is the TOTAL budget as a plain number; convert "40k" to
  40000 and "1.5 lakh" to 150000. Use the ISO currency code.
- If the message is a follow-up ("make it cheaper", "add a day"), fill in
  only what the message itself states.
"""


ITINERARY_REVISION_NOTE = """
This is revision {revision} of the itinerary. An automated reviewer rejected
the previous draft for these reasons:
{feedback}

Previous draft:
{previous_itinerary}

Rewrite the COMPLETE itinerary so every issue above is fixed, keeping the
parts that were fine.
"""


QUALITY_NOTES_TEMPLATE = """
Automated review of the itinerary (score {score}):
{lines}
"""
