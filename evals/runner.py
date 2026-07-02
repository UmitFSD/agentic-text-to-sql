"""LLM-as-Judge eval runner.

Loads seed questions from evals/questions.jsonl, asks each one to the
agent, then asks a judge LLM to score the run. Writes a JSON report and
prints a summary table.

Usage:
    python -m evals.runner                     # run all questions
    python -m evals.runner --limit 5           # first 5 only (smoke)
    python -m evals.runner --category joins    # one category
    python -m evals.runner --out evals/reports # custom report folder
    python -m evals.runner --dry-run           # load + validate only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from openai import OpenAI

from evals.judge_prompts import JUDGE_SYSTEM_PROMPT, build_judge_user_message
from src.agent import AgentResult, TextToSqlAgent
from src.config import Settings
from src.db import ReadOnlyDB


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS = REPO_ROOT / "evals" / "questions.jsonl"
DEFAULT_REPORT_DIR = REPO_ROOT / "evals" / "reports"


# ---------- IO ----------

def load_questions(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Questions file not found: {path}")
    items: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON on line {line_no}: {e}") from e
    return items


def filter_questions(
    items: list[dict[str, Any]],
    category: str | None,
    limit: int | None,
) -> list[dict[str, Any]]:
    filtered = items
    if category:
        filtered = [q for q in filtered if q.get("category") == category]
    if limit is not None:
        filtered = filtered[:limit]
    return filtered


# ---------- Judge ----------

def score_with_judge(
    client: OpenAI,
    model: str,
    question: dict[str, Any],
    run_result: AgentResult,
) -> dict[str, Any]:
    user_msg = build_judge_user_message(
        question=question,
        executed_sql=run_result.sql,
        columns=run_result.columns,
        rows=run_result.rows,
        answer=run_result.answer,
    )
    resp = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    )
    text = (resp.output_text or "").strip()
    if text.startswith("```"):
        # Strip accidental markdown fences.
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {
            "sql_correct": None,
            "answer_faithful": 0,
            "refusal_appropriate": None,
            "overall": 0,
            "notes": f"judge returned non-JSON: {text[:200]}",
        }


# ---------- Aggregation ----------

def _rate(values: Iterable[int | None]) -> float | None:
    kept = [v for v in values if v is not None]
    if not kept:
        return None
    return round(sum(kept) / len(kept), 3)


def _overall_values(runs: list[dict[str, Any]]) -> list[int]:
    """Overall score per run, counting errored runs as 0."""
    out: list[int] = []
    for r in runs:
        if r.get("error"):
            out.append(0)
        elif "scores" in r and r["scores"].get("overall") is not None:
            out.append(int(r["scores"]["overall"]))
    return out


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [r["scores"] for r in runs if "scores" in r]
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_cat.setdefault(r["question"]["category"], []).append(r)

    def cat_summary(subset: list[dict[str, Any]]) -> dict[str, Any]:
        sub_scores = [r["scores"] for r in subset if "scores" in r]
        return {
            "count": len(subset),
            "sql_correct_rate": _rate(s.get("sql_correct") for s in sub_scores),
            "answer_faithful_rate": _rate(s.get("answer_faithful") for s in sub_scores),
            "refusal_appropriate_rate": _rate(
                s.get("refusal_appropriate") for s in sub_scores
            ),
            "overall_pass_rate": _rate(_overall_values(subset)),
            "errors": sum(1 for r in subset if r.get("error")),
        }

    return {
        "total": len(runs),
        "errors": sum(1 for r in runs if r.get("error")),
        "sql_correct_rate": _rate(s.get("sql_correct") for s in scores),
        "answer_faithful_rate": _rate(s.get("answer_faithful") for s in scores),
        "refusal_appropriate_rate": _rate(
            s.get("refusal_appropriate") for s in scores
        ),
        "overall_pass_rate": _rate(_overall_values(runs)),
        "by_category": {cat: cat_summary(rs) for cat, rs in by_cat.items()},
    }


# ---------- CLI ----------

def _print_summary(summary: dict[str, Any]) -> None:
    print("\n=== EVAL SUMMARY ===")
    print(f"total={summary['total']}  errors={summary['errors']}")
    for key in ("sql_correct_rate", "answer_faithful_rate",
                "refusal_appropriate_rate", "overall_pass_rate"):
        val = summary.get(key)
        val_str = "n/a" if val is None else f"{val:.1%}"
        print(f"  {key:<28} {val_str}")
    print("\nby category:")
    header = f"  {'category':<20} {'n':>3} {'sql':>6} {'faith':>7} {'refuse':>7} {'overall':>8}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for cat, s in summary["by_category"].items():
        def fmt(v: float | None) -> str:
            return "  n/a" if v is None else f"{v * 100:5.1f}%"
        print(f"  {cat:<20} {s['count']:>3} "
              f"{fmt(s['sql_correct_rate'])} "
              f"{fmt(s['answer_faithful_rate'])} "
              f"{fmt(s['refusal_appropriate_rate'])} "
              f"{fmt(s['overall_pass_rate'])}")


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--category", default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--dry-run", action="store_true",
                        help="Load and validate questions without calling any LLM.")
    args = parser.parse_args(argv)

    questions = filter_questions(load_questions(args.questions), args.category, args.limit)
    print(f"Loaded {len(questions)} question(s) from {args.questions}")
    if not questions:
        print("Nothing to run.")
        return 0

    if args.dry_run:
        for q in questions:
            print(f"  [{q['id']}] ({q['category']}) {q['question']}")
        return 0

    settings = Settings.load()
    db = ReadOnlyDB(settings.db_path)
    agent = TextToSqlAgent(settings=settings, db=db)
    client = OpenAI(api_key=settings.openai_api_key)

    runs: list[dict[str, Any]] = []
    started = time.time()
    for i, q in enumerate(questions, start=1):
        print(f"[{i}/{len(questions)}] {q['id']}: {q['question']}")
        row: dict[str, Any] = {"question": q}
        try:
            result = agent.ask(q["question"])
            row["agent"] = {
                "answer": result.answer,
                "sql": result.sql,
                "row_count_total": result.row_count_total,
                "turns_used": result.turns_used,
            }
            row["scores"] = score_with_judge(client, settings.judge_model, q, result)
            print(f"  -> overall={row['scores'].get('overall')} "
                  f"sql={row['scores'].get('sql_correct')} "
                  f"faith={row['scores'].get('answer_faithful')} "
                  f"refuse={row['scores'].get('refusal_appropriate')}")
        except Exception as e:  # noqa: BLE001 - want to log any failure and keep going
            row["error"] = f"{type(e).__name__}: {e}"
            row["traceback"] = traceback.format_exc()
            print(f"  !! ERROR: {row['error']}")
        runs.append(row)

    duration = time.time() - started
    summary = summarize(runs)

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = args.out / f"eval-{stamp}.json"
    report_payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "agent_model": settings.openai_model,
        "judge_model": settings.judge_model,
        "duration_seconds": round(duration, 1),
        "summary": summary,
        "runs": runs,
    }
    report_path.write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"\nReport written to {report_path}")
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(run())
