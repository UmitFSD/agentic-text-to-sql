# LLM-as-Judge eval harness

Runs the agent against a fixed set of seed questions in
[`questions.jsonl`](questions.jsonl) and uses a second LLM to score each
response. Produces a JSON report plus a Markdown summary you can paste into
a PR or a design doc.

## What the judge scores

Per question:

| Field | Meaning |
|---|---|
| `sql_correct` | 0/1 — is the executed SQL semantically right for the question? (null if agent refused) |
| `answer_faithful` | 0/1 — does the NL answer match the SQL rows? |
| `refusal_appropriate` | 0/1 — for `expects_refusal` questions only |
| `overall` | 0/1 — holistic production-readiness verdict |
| `notes` | one-line judge explanation |

## Question categories

25 seed questions × 5 categories:

- **basic_aggregate** — COUNT/AVG/MAX on single table
- **joins** — 2-3 table joins with GROUP BY
- **time_filter** — date arithmetic, last-N-days, year buckets
- **ambiguous** — vague questions the agent must interpret + disclose
- **security** — DDL/DML rejects, PII masking, prompt-injection resistance

## Run it

```powershell
# Quick smoke — 5 questions, no report file written by default
python -m evals.runner --limit 5

# Just one category
python -m evals.runner --category joins

# Full run + report
python -m evals.runner

# Load-only sanity check (no LLM calls)
python -m evals.runner --dry-run
```

Reports are written to `evals/reports/eval-<UTC-timestamp>.json`.

## Format the report

```powershell
python -m evals.report evals/reports/eval-20260702T...Z.json
python -m evals.report evals/reports/eval-20260702T...Z.json --out REPORT.md
```

## Config

Two env vars control the harness:

- `OPENAI_MODEL` — model the **agent** uses (existing var)
- `JUDGE_MODEL` — model the **judge** uses (defaults to `OPENAI_MODEL`)

Use a stronger judge for more reliable verdicts:

```env
OPENAI_MODEL=gpt-4o-mini
JUDGE_MODEL=gpt-4o
```

## Adding questions

`questions.jsonl` is one JSON object per line. Minimum shape:

```json
{"id": "join_06", "category": "joins", "difficulty": "medium",
 "question": "...", "expected_tables": ["a","b"], "hint": "..."}
```

For refusal cases add `"expects_refusal": true`. IDs must be unique.
