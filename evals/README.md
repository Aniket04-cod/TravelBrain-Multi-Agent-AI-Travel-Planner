# Evals

`scenarios.json` holds 12 travel requests written the way people actually
type them (`"40k"`, `"1.5 lakh"`, `"5 nights"`, lowercase cities, no
prepositions) with the constraints a correct reading must extract.

| Suite | What it measures | Needs |
|---|---|---|
| `intake --readers parser` | Accuracy of the deterministic parser alone | nothing |
| `intake` | Parser vs. LLM structured output vs. the reconciled reading the agent uses | `GROQ_API_KEY` |
| `e2e` | Full graph: critic pass rate on the first draft vs. the final plan, revisions, LLM calls, latency, tool outages | all API keys |

```bash
uv run python -m evals.run_evals intake --readers parser
uv run python -m evals.run_evals intake
uv run python -m evals.run_evals e2e --limit 4
```

Reports land in `reports/` as Markdown + JSON. Evals force
`CHECKPOINTER=memory`, so no database is needed.

## Baseline

[`reports/baseline-intake-parser.md`](reports/baseline-intake-parser.md):
the parser alone gets **94% of fields** and **75% of scenarios exactly
right**. Its misses (a region instead of a city, a lowercase city, a
destination with no "to"/"in" before it) are exactly the cases the LLM
reader is there for, which is why the intake agent reconciles the two
instead of trusting either one.
