<h1 align="center">TravelBrain</h1>

<p align="center">
  <img src="https://img.shields.io/badge/LangGraph-multi--agent-0d9488.svg" alt="LangGraph">
  <img src="https://img.shields.io/badge/MCP-tools-7c3aed.svg" alt="MCP">
  <img src="https://img.shields.io/badge/tests-66%20passing-16a34a.svg" alt="Tests">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-blue.svg" alt="License"></a>
</p>

<p align="center">
  A multi-agent AI travel planner that checks its own work. Describe a trip in
  plain English and a LangGraph team of agents researches flights, hotels and
  weather in parallel, drafts a day-by-day itinerary, then <b>reviews that draft
  against your constraints and rewrites it</b> until it fits.
</p>

---

## Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Engineering highlights](#engineering-highlights)
- [Getting started](#getting-started)
- [API](#api)
- [Testing and evaluation](#testing-and-evaluation)
- [Project layout](#project-layout)
- [Troubleshooting](#troubleshooting)
- [Acknowledgements](#acknowledgements)

## What it does

> *"Honeymoon to Bali, 5 nights, budget $3,000"*

1. **Understands the request.** An intake agent extracts typed constraints:
   Bali, 6 days, 2 travellers, 3,000 USD. The UI shows them so a misreading is
   visible before you trust the plan.
2. **Researches in parallel.** Flight, hotel and weather agents call live data
   through MCP servers at the same time.
3. **Drafts an itinerary** with one section per day and a total cost.
4. **Reviews the draft.** A critic checks that every day is planned, the total
   fits the budget in the right currency, the destination is right, and rain
   in the forecast comes with indoor options. If a check fails, the draft goes
   back with specific feedback.
5. **Writes the final plan**, and says plainly if any live data was unavailable
   or any issue is still unresolved.

The UI streams each of these steps as it happens.

## Architecture

```mermaid
flowchart LR
    S([request]) --> I[intake_agent<br/><small>structured TripRequest</small>]
    I --> F[flight_agent<br/><small>AviationStack MCP</small>]
    I --> H[hotel_agent<br/><small>Tavily MCP</small>]
    I --> W[weather_agent<br/><small>OpenWeather MCP</small>]
    F --> D[itinerary_agent]
    H --> D
    W --> D
    D --> C{critic_agent<br/><small>rule-based checks</small>}
    C -- "fails, revisions left" --> D
    C -- "passes / budget spent" --> X[final_agent]
    X --> E([plan + review])
```

| Layer | Technology |
|---|---|
| Orchestration | LangGraph `StateGraph`: parallel fan-out/fan-in, conditional edges, reducers |
| LLM | Groq (`openai/gpt-oss-20b` by default) via LangChain, structured output with Pydantic |
| Tools | MCP: Tavily (remote, HTTP), AviationStack and a custom weather server (local, stdio) |
| Memory | LangGraph checkpointer: PostgreSQL, or in-memory for development |
| Caching | Redis, optional, with fail-open behaviour |
| API / UI | FastAPI with Server-Sent Events; plain JS frontend |

## Engineering highlights

**Structured intake with a deterministic cross-check**
([`intake_agent.py`](src/agents/intake_agent.py), [`trip_parser.py`](src/agents/trip_parser.py))
The LLM fills a Pydantic `TripRequest` through structured output. A regex
parser reads the same message at the same time. Numbers the user actually typed
(`"5 nights"`, `"40k"`, `"1.5 lakh"`) take the parser's reading, because models
round and misread them. If the LLM call fails, the parser's result is used
alone. A follow-up such as *"make it 3 days"* updates the trip already on the
thread instead of starting a new one.

**Parallel research with reducer-safe state**
([`graph.py`](src/graph/graph.py), [`state.py`](src/graph/state.py))
The three research agents run in the same superstep, so a request takes as
long as the slowest lookup, not the sum of all three. Lookups inside each node
(airports and airlines, current weather and forecast) also run concurrently
with `asyncio.gather`. Keys written by more than one node have reducers. The
counters use a *reset-on-`None`* reducer, so `llm_calls` and `agent_errors`
start from zero on each request even though the checkpointer keeps the rest
of the thread's state.

**A critic loop that is cheap and reproducible**
([`quality.py`](src/agents/quality.py), [`critic_agent.py`](src/agents/critic_agent.py))
The review uses plain functions, not a second LLM opinion. It is free to run
on every request, gives the same result every time, and is easy to test.
Blocking failures send the draft back with the specific problem (for example
"*missing Day 3, total is 45% over the 1,000 EUR budget*") for at most
`MAX_ITINERARY_REVISIONS` rounds. The offline evals reuse the same checks.

**Graceful degradation**
Every tool call is wrapped. A Tavily outage costs you the hotel section, not
the whole plan. The failure is recorded in `agent_errors`, shown in the UI,
and the final agent is told not to invent data for the missing section.

**Real progress over SSE**
([`runner.py`](src/graph/runner.py), [`app.py`](app.py))
`POST /api/travel/stream` runs the graph on a worker thread, with the
session's credentials bound through a `ContextVar`, and streams one event per
finished node. The frontend shows the parallel research, each critic verdict
and each rewrite as they happen. The earlier timer-driven progress bar is gone.

## Getting started

### Prerequisites

- Python 3.11 and [uv](https://docs.astral.sh/uv/)
- API keys (all have free tiers): [Groq](https://console.groq.com/),
  [Tavily](https://tavily.com/), [AviationStack](https://aviationstack.com/),
  [OpenWeather](https://openweathermap.org/api)
- PostgreSQL, optional (see `CHECKPOINTER` below)

### Install and run

```bash
git clone https://github.com/Aniket04-cod/TravelBrain-Multi-Agent-AI-Travel-Planner.git
cd TravelBrain-Multi-Agent-AI-Travel-Planner
uv sync
cp .env.example .env   # then fill in your keys
uv run python app.py
```

Open <http://127.0.0.1:8000>. You can also paste keys into the in-app
**Settings** panel. They stay in server memory for your session only.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | required | Powers every agent |
| `TAVILY_API_KEY` / `AVIATIONSTACK_API_KEY` / `OPENWEATHER_API_KEY` | required | Live hotel, flight and weather data |
| `CHECKPOINTER` | `postgres` | `memory` runs without a database; threads are lost on restart |
| `DATABASE_URL` | required for `postgres` | Where conversation threads are saved |
| `MAX_ITINERARY_REVISIONS` | `2` | How many rewrites the critic may ask for (`0` = review only) |
| `BUDGET_TOLERANCE` | `0.05` | How far over budget a total may be before the check fails |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Any chat model your Groq key can use |
| `REDIS_URL` | unset | Enables the tool-result cache |

### Docker

```bash
docker compose up --build                       # app + Redis
docker compose --profile local-db up --build    # also a local PostgreSQL
```

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/travel/stream` | `{message, thread_id?}`. Server-Sent Events: `start`, one `node` per agent, then `result` |
| `POST` | `/api/travel` | The same request as a single JSON response |
| `GET` / `POST` / `DELETE` | `/api/config` | Session credentials (values are never echoed back) |
| `GET` | `/health` | Readiness and cache status |

A `result` includes the answer, the extracted `trip`, the critic's `critique`
(per-check pass/fail and score), `revisions`, `llm_calls` and `agent_errors`.

## Testing and evaluation

```bash
uv run pytest                                            # 66 tests, no keys or network needed
uv run python -m evals.run_evals intake --readers parser # baseline, no keys
uv run python -m evals.run_evals intake                  # parser vs LLM vs reconciled
uv run python -m evals.run_evals e2e --limit 4           # full graph, all keys
```

- **Unit and graph tests** use a fake chat model and stubbed MCP tools. They
  cover the parser, every quality check, tool outages mid-run, the revision
  loop and its limit, parallel execution, per-request counters on a reused
  thread, credentials reaching worker threads, and the SSE endpoint.
- **Evals** ([`evals/`](evals/)) run 12 realistic requests. The intake suite
  scores each extractor per field. The e2e suite reports the critic's pass
  rate on the first draft against the final plan, which measures how much the
  revision loop actually adds. The parser-only baseline is committed:
  94% field accuracy.
- **CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs ruff,
  pytest with coverage and the parser eval on every push.

## Project layout

```
app.py                     FastAPI app: JSON + SSE endpoints, session credentials
src/
  agents/
    intake_agent.py        free text -> TripRequest (LLM + parser, follow-up merge)
    trip_parser.py         deterministic extraction and reconciliation
    schemas.py             TripRequest contract shared by all agents
    flight_agent.py        AviationStack MCP + LLM guidance
    hotel_agent.py         Tavily MCP search
    weather_agent.py       weather MCP server
    itinerary_agent.py     drafts and revises the day-by-day plan
    quality.py             rule-based itinerary checks
    critic_agent.py        runs the checks and routes revise/finalize
    final_agent.py         user-facing answer
  graph/                   state + reducers, graph wiring, run/stream entry points
  mcp_servers/             MCP client registry and the custom weather server
  clients/                 LLM, checkpointer, Redis cache
evals/                     scenario set, harness and reports
tests/                     pytest suite
```

## Troubleshooting

<details>
<summary><b>"Model does not exist"</b></summary>

Groq retires models from time to time. List the models your key can use and
set one as `GROQ_MODEL`:

```bash
curl -s https://api.groq.com/openai/v1/models -H "Authorization: Bearer $GROQ_API_KEY"
```
</details>

<details>
<summary><b>"DATABASE_URL is missing"</b></summary>

Set `CHECKPOINTER=memory` to run without a database, or point `DATABASE_URL`
at any PostgreSQL instance.
</details>

<details>
<summary><b>A section says "unavailable"</b></summary>

That tool call failed (rate limit, bad key, outage) and the agent moved on
without it. The *Automated plan review* panel lists which agents were
affected, and the server log has the details.
</details>

## Acknowledgements

- Based on [TravelBrain](https://github.com/KalyanM45/TravelBrain-Multi-Agent-AI-Travel-Planner)
  by Kalyan Murapaka. This fork adds the structured intake, parallel research,
  the critic and revision loop, SSE streaming, the evaluation harness, the test
  suite and CI.
- [Groq](https://groq.com/), [Tavily](https://tavily.com/),
  [AviationStack](https://aviationstack.com/) and
  [OpenWeather](https://openweathermap.org/) for inference and live travel data.

Licensed under the **GNU General Public License v3.0**. See [LICENSE](LICENSE).
