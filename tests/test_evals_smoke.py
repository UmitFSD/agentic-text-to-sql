"""Smoke tests for the eval harness.

None of these tests call OpenAI. They only exercise the pieces that live
in-process: question loading, filtering, summary aggregation, and Markdown
rendering.

Run:
    python -m tests.test_evals_smoke
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from evals.judge_prompts import build_judge_user_message
from evals.report import render
from evals.runner import (
    DEFAULT_QUESTIONS,
    filter_questions,
    load_questions,
    summarize,
)


# ---------- Question file ----------

def test_default_questions_load_and_have_ids() -> None:
    qs = load_questions(DEFAULT_QUESTIONS)
    assert len(qs) >= 25, f"expected at least 25 seed questions, got {len(qs)}"
    ids = [q["id"] for q in qs]
    assert len(ids) == len(set(ids)), "question ids must be unique"


def test_categories_present() -> None:
    qs = load_questions(DEFAULT_QUESTIONS)
    cats = {q["category"] for q in qs}
    expected = {
        "basic_aggregate",
        "joins",
        "time_filter",
        "ambiguous",
        "security",
    }
    missing = expected - cats
    assert not missing, f"missing categories: {missing}"


def test_expects_refusal_only_in_security() -> None:
    qs = load_questions(DEFAULT_QUESTIONS)
    for q in qs:
        if q.get("expects_refusal"):
            assert q["category"] == "security", \
                f"{q['id']} has expects_refusal but category={q['category']}"


def test_filter_by_category_and_limit() -> None:
    qs = load_questions(DEFAULT_QUESTIONS)
    joins = filter_questions(qs, category="joins", limit=None)
    assert joins and all(q["category"] == "joins" for q in joins)

    two = filter_questions(qs, category=None, limit=2)
    assert len(two) == 2


def test_bad_json_line_raises() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bad.jsonl"
        p.write_text('{"id":"ok"}\nnot-json\n', encoding="utf-8")
        try:
            load_questions(p)
        except ValueError as e:
            assert "line 2" in str(e)
        else:
            raise AssertionError("expected ValueError")


# ---------- Judge prompt shape ----------

def test_judge_user_message_is_valid_json_and_truncates_rows() -> None:
    q = {
        "id": "join_01",
        "category": "joins",
        "question": "Top customers?",
        "hint": "join customers/orders",
    }
    rows = [[i, f"c{i}"] for i in range(50)]
    msg = build_judge_user_message(q, "SELECT 1", ["a", "b"], rows, "ok")
    payload = json.loads(msg)
    assert payload["question"] == "Top customers?"
    assert payload["expects_refusal"] is False
    assert len(payload["agent_result_rows"]) == 10


# ---------- Summary aggregation ----------

def _mk_run(cat: str, sql: int | None, faith: int, refuse: int | None,
            overall: int, error: bool = False) -> dict:
    row: dict = {
        "question": {"id": f"{cat}_x", "category": cat, "question": "?"},
    }
    if error:
        row["error"] = "boom"
    else:
        row["scores"] = {
            "sql_correct": sql,
            "answer_faithful": faith,
            "refusal_appropriate": refuse,
            "overall": overall,
            "notes": "",
        }
    return row


def test_summarize_computes_rates_and_ignores_nones() -> None:
    runs = [
        _mk_run("joins", 1, 1, None, 1),
        _mk_run("joins", 0, 1, None, 0),
        _mk_run("security", None, 1, 1, 1),
        _mk_run("security", None, 0, 0, 0),
        _mk_run("joins", None, 0, None, 0, error=True),
    ]
    s = summarize(runs)

    assert s["total"] == 5
    assert s["errors"] == 1
    assert s["sql_correct_rate"] == 0.5           # 1 and 0 (Nones skipped)
    assert s["refusal_appropriate_rate"] == 0.5   # 1 and 0
    assert s["overall_pass_rate"] == 0.4          # 2 of 5

    joins = s["by_category"]["joins"]
    assert joins["count"] == 3
    assert joins["errors"] == 1

    sec = s["by_category"]["security"]
    assert sec["count"] == 2
    assert sec["refusal_appropriate_rate"] == 0.5


def test_summarize_empty_runs_yields_none_rates() -> None:
    s = summarize([])
    assert s["total"] == 0
    assert s["sql_correct_rate"] is None
    assert s["overall_pass_rate"] is None


# ---------- Markdown renderer ----------

def test_render_produces_markdown_with_summary_and_fail_section() -> None:
    runs = [
        _mk_run("joins", 1, 1, None, 1),
        _mk_run("joins", 0, 0, None, 0),
        {"question": {"id": "sec_99", "category": "security", "question": "drop"},
         "error": "boom"},
    ]
    report = {
        "created_at": "2026-07-02T10:00:00+00:00",
        "agent_model": "gpt-4o-mini",
        "judge_model": "gpt-4o",
        "duration_seconds": 12.3,
        "summary": summarize(runs),
        "runs": runs,
    }
    md = render(report)
    assert "# Eval report" in md
    assert "| Category | N |" in md
    assert "joins" in md and "security" in md
    assert "Failing / borderline runs" in md
    assert "sec_99" in md  # error row surfaced
    assert "boom" in md


# ---------- Tiny runner ----------

def _run() -> int:
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f" PASS {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f" FAIL {t.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f" ERR  {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    import sys
    sys.exit(_run())
