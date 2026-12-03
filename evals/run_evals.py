"""
Offline evaluation harness for TravelBrain.

Two suites, both driven by evals/scenarios.json:

intake
    Field-level accuracy of constraint extraction. Scores three readers
    side by side so the value of each is measurable:
      parser      deterministic regex parser only (no API key needed)
      llm         structured-output LLM only
      reconciled  what the intake agent actually uses (LLM + parser)

e2e
    Runs the full graph per scenario and records whether the critic passed
    the FIRST draft, whether the FINAL plan passed, how many revisions it
    took, LLM calls, tool errors and latency. The gap between first-draft
    and final pass rate is the critic loop's measurable contribution.

Usage
    uv run python -m evals.run_evals intake --readers parser
    uv run python -m evals.run_evals intake
    uv run python -m evals.run_evals e2e --limit 3

Each run writes evals/reports/<suite>-<timestamp>.{json,md}.
"""

import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCENARIOS = ROOT / "scenarios.json"
REPORTS = ROOT / "reports"

READERS = ("parser", "llm", "reconciled")


def load_scenarios(limit: int | None = None, only: list[str] | None = None) -> list[dict]:
    scenarios = json.loads(SCENARIOS.read_text(encoding="utf-8"))

    if only:
        scenarios = [s for s in scenarios if s["id"] in only]

    return scenarios[:limit] if limit else scenarios


# =========================
# Field matching
# =========================


def field_matches(field: str, expected, actual) -> bool:
    if actual is None:
        return False

    if field == "budget_amount":
        return abs(float(actual) - float(expected)) <= 0.01 * float(expected)

    if isinstance(expected, str):
        a, e = str(actual).strip().lower(), expected.strip().lower()
        # "New York City" vs "New York" both count for place names.
        if field in ("destination", "origin", "travel_dates"):
            return e in a or a in e
        return a == e

    return actual == expected


def score_trip(expected: dict, trip: dict) -> dict:
    fields = {
        field: field_matches(field, value, trip.get(field))
        for field, value in expected.items()
    }

    return {
        "fields": fields,
        "correct": sum(fields.values()),
        "total": len(fields),
        "exact": all(fields.values()),
    }


# =========================
# Intake suite
# =========================


def read_trip(reader: str, query: str) -> dict:
    from src.agents.intake_agent import understand_request
    from src.agents.trip_parser import parse_trip_heuristically

    if reader == "parser":
        return parse_trip_heuristically(query).model_dump()

    if reader == "llm":
        from langchain_core.messages import HumanMessage, SystemMessage

        from src.agents.prompts import INTAKE_AGENT_PROMPT, INTAKE_SYSTEM_PROMPT
        from src.agents.schemas import TripRequest
        from src.clients.llm import get_llm

        trip = get_llm().with_structured_output(TripRequest).invoke([
            SystemMessage(content=INTAKE_SYSTEM_PROMPT),
            HumanMessage(content=INTAKE_AGENT_PROMPT.format(
                query=query, today=datetime.now().date().isoformat()
            )),
        ])
        return trip.model_dump()

    trip, _, _ = understand_request(query)
    return trip.model_dump()


def run_intake(scenarios: list[dict], readers: list[str]) -> dict:
    rows = []

    for scenario in scenarios:
        row = {"id": scenario["id"], "query": scenario["query"], "readers": {}}

        for reader in readers:
            try:
                trip = read_trip(reader, scenario["query"])
                row["readers"][reader] = {**score_trip(scenario["expect"], trip), "trip": trip}
            except Exception as error:
                row["readers"][reader] = {"error": str(error), "correct": 0,
                                          "total": len(scenario["expect"]), "exact": False, "fields": {}}

        rows.append(row)
        marks = "  ".join(
            f"{r}={row['readers'][r]['correct']}/{row['readers'][r]['total']}" for r in readers
        )
        print(f"  {scenario['id']:<26} {marks}")

    summary = {}
    for reader in readers:
        results = [row["readers"][reader] for row in rows]
        correct = sum(r["correct"] for r in results)
        total = sum(r["total"] for r in results)
        summary[reader] = {
            "field_accuracy": round(correct / total, 3) if total else 0.0,
            "exact_match_rate": round(sum(r["exact"] for r in results) / len(results), 3),
            "errors": sum("error" in r for r in results),
        }

    return {"suite": "intake", "readers": readers, "summary": summary, "rows": rows}


def intake_markdown(report: dict) -> str:
    readers = report["readers"]
    lines = [
        f"# Intake extraction eval - {report['timestamp']}",
        "",
        f"Scenarios: {len(report['rows'])} · model: `{report['model']}`",
        "",
        "| Reader | Field accuracy | Exact-match rate | Errors |",
        "|---|---|---|---|",
    ]

    for reader in readers:
        s = report["summary"][reader]
        lines.append(f"| {reader} | {s['field_accuracy']:.0%} | {s['exact_match_rate']:.0%} | {s['errors']} |")

    lines += ["", "| Scenario | " + " | ".join(readers) + " | Missed fields |", "|---|" + "---|" * (len(readers) + 1)]

    for row in report["rows"]:
        cells = [f"{row['readers'][r]['correct']}/{row['readers'][r]['total']}" for r in readers]
        last = row["readers"][readers[-1]]
        missed = ", ".join(f for f, ok in last.get("fields", {}).items() if not ok) or "-"
        lines.append(f"| {row['id']} | " + " | ".join(cells) + f" | {missed} |")

    return "\n".join(lines) + "\n"


# =========================
# End-to-end suite
# =========================


def run_e2e(scenarios: list[dict]) -> dict:
    from src.graph.runner import stream_travel_agent

    rows = []

    for scenario in scenarios:
        started = time.monotonic()
        critic_events, result, error = [], None, None

        try:
            for event in stream_travel_agent(scenario["query"]):
                if event.get("node") == "critic_agent":
                    critic_events.append(event["critique"])
                if event["type"] == "result":
                    result = event
        except Exception as exc:
            error = str(exc)

        row = {
            "id": scenario["id"],
            "error": error,
            "latency_s": round(time.monotonic() - started, 1),
        }

        if result:
            row.update({
                "first_draft_passed": bool(critic_events and critic_events[0]["passed"]),
                "final_passed": bool(result["critique"].get("passed")),
                "final_score": result["critique"].get("score"),
                "revisions": result["revisions"],
                "llm_calls": result["llm_calls"],
                "tool_errors": result["agent_errors"],
                "intake": score_trip(scenario["expect"], result["trip"]),
                "failed_checks": [c["name"] for c in result["critique"].get("checks", []) if not c["passed"]],
            })

        rows.append(row)
        status = "ERROR" if error else ("PASS" if row.get("final_passed") else "FAIL")
        print(f"  {scenario['id']:<26} {status:<5} revisions={row.get('revisions', '-')} {row['latency_s']}s")

    done = [r for r in rows if not r["error"]]

    def rate(key):
        return round(sum(r[key] for r in done) / len(done), 3) if done else 0.0

    summary = {
        "scenarios": len(rows),
        "errors": len(rows) - len(done),
        "first_draft_pass_rate": rate("first_draft_passed"),
        "final_pass_rate": rate("final_passed"),
        "mean_revisions": round(statistics.mean(r["revisions"] for r in done), 2) if done else 0,
        "mean_llm_calls": round(statistics.mean(r["llm_calls"] for r in done), 2) if done else 0,
        "median_latency_s": statistics.median(r["latency_s"] for r in done) if done else 0,
        "runs_with_tool_errors": sum(bool(r["tool_errors"]) for r in done),
    }

    return {"suite": "e2e", "summary": summary, "rows": rows}


def e2e_markdown(report: dict) -> str:
    s = report["summary"]
    lines = [
        f"# End-to-end eval - {report['timestamp']}",
        "",
        f"Model: `{report['model']}` · max revisions: {report['max_revisions']}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Scenarios | {s['scenarios']} ({s['errors']} errored) |",
        f"| Critic pass rate, first draft | {s['first_draft_pass_rate']:.0%} |",
        f"| Critic pass rate, final plan | {s['final_pass_rate']:.0%} |",
        f"| Mean revisions | {s['mean_revisions']} |",
        f"| Mean LLM calls | {s['mean_llm_calls']} |",
        f"| Median latency | {s['median_latency_s']}s |",
        f"| Runs with a tool outage | {s['runs_with_tool_errors']} |",
        "",
        "| Scenario | First draft | Final | Revisions | Intake fields | Failed checks | Latency |",
        "|---|---|---|---|---|---|---|",
    ]

    for r in report["rows"]:
        if r["error"]:
            lines.append(f"| {r['id']} | error | error | - | - | {r['error'][:60]} | {r['latency_s']}s |")
            continue

        lines.append(
            f"| {r['id']} | {'pass' if r['first_draft_passed'] else 'fail'} | "
            f"{'pass' if r['final_passed'] else 'fail'} | {r['revisions']} | "
            f"{r['intake']['correct']}/{r['intake']['total']} | "
            f"{', '.join(r['failed_checks']) or '-'} | {r['latency_s']}s |"
        )

    return "\n".join(lines) + "\n"


# =========================
# CLI
# =========================


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suite", choices=["intake", "e2e"])
    parser.add_argument("--readers", nargs="+", choices=READERS, default=list(READERS),
                        help="intake suite only: which extractors to score")
    parser.add_argument("--limit", type=int, help="only run the first N scenarios")
    parser.add_argument("--only", nargs="+", help="scenario ids to run")
    parser.add_argument("--no-write", action="store_true", help="print only, do not write a report")
    args = parser.parse_args(argv)

    import os

    # Evals never need conversation history across runs.
    os.environ.setdefault("CHECKPOINTER", "memory")

    from src.config.settings import GROQ_MODEL, MAX_ITINERARY_REVISIONS

    scenarios = load_scenarios(args.limit, args.only)
    print(f"Running {args.suite} suite on {len(scenarios)} scenario(s)")

    if args.suite == "intake":
        report = run_intake(scenarios, args.readers)
        render = intake_markdown
    else:
        report = run_e2e(scenarios)
        render = e2e_markdown

    report["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    needs_llm = args.suite == "e2e" or set(args.readers) - {"parser"}
    report["model"] = GROQ_MODEL if needs_llm else "none (parser only)"
    report["max_revisions"] = MAX_ITINERARY_REVISIONS

    markdown = render(report)
    print()
    print(markdown)

    if not args.no_write:
        REPORTS.mkdir(exist_ok=True)
        stem = f"{args.suite}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        (REPORTS / f"{stem}.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        (REPORTS / f"{stem}.md").write_text(markdown, encoding="utf-8")
        print(f"Wrote evals/reports/{stem}.md")

    return 0


if __name__ == "__main__":
    sys.exit(main())
