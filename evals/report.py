"""Turn an eval JSON report into a compact Markdown summary.

Usage:
    python -m evals.report evals/reports/eval-2026...json
    python -m evals.report evals/reports/eval-2026...json --out REPORT.md

If --out is omitted the markdown is printed to stdout.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:.1f}%"


def render(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines: list[str] = []
    lines.append(f"# Eval report ({report['created_at']})")
    lines.append("")
    lines.append(f"- **Agent model:** `{report['agent_model']}`")
    lines.append(f"- **Judge model:** `{report['judge_model']}`")
    lines.append(f"- **Duration:** {report['duration_seconds']}s")
    lines.append(f"- **Total questions:** {s['total']}  •  errors: {s['errors']}")
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    lines.append("| Metric | Rate |")
    lines.append("|---|---|")
    lines.append(f"| SQL correct | {_pct(s['sql_correct_rate'])} |")
    lines.append(f"| Answer faithful | {_pct(s['answer_faithful_rate'])} |")
    lines.append(f"| Refusal appropriate | {_pct(s['refusal_appropriate_rate'])} |")
    lines.append(f"| **Overall pass** | **{_pct(s['overall_pass_rate'])}** |")
    lines.append("")
    lines.append("## By category")
    lines.append("")
    lines.append("| Category | N | SQL | Faithful | Refusal | Overall | Errors |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for cat, cs in s["by_category"].items():
        lines.append(
            f"| {cat} | {cs['count']} | {_pct(cs['sql_correct_rate'])} | "
            f"{_pct(cs['answer_faithful_rate'])} | "
            f"{_pct(cs['refusal_appropriate_rate'])} | "
            f"{_pct(cs['overall_pass_rate'])} | {cs['errors']} |"
        )
    lines.append("")
    lines.append("## Failing / borderline runs")
    lines.append("")
    fails = [r for r in report["runs"]
             if r.get("error") or (r.get("scores", {}).get("overall") == 0)]
    if not fails:
        lines.append("_All runs passed._")
    else:
        for r in fails:
            q = r["question"]
            lines.append(f"### `{q['id']}` — {q['category']}")
            lines.append("")
            lines.append(f"> {q['question']}")
            lines.append("")
            if r.get("error"):
                lines.append(f"- **Error:** `{r['error']}`")
            else:
                scores = r["scores"]
                agent = r.get("agent", {})
                lines.append(f"- **Scores:** {json.dumps(scores, ensure_ascii=False)}")
                if agent.get("sql"):
                    lines.append(f"- **SQL:** `{agent['sql']}`")
                if agent.get("answer"):
                    lines.append(f"- **Answer:** {agent['answer']}")
            lines.append("")
    return "\n".join(lines)


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Path to eval-*.json file")
    parser.add_argument("--out", type=Path, default=None,
                        help="Write markdown to this file (default: stdout)")
    args = parser.parse_args(argv)

    payload = json.loads(args.report.read_text(encoding="utf-8"))
    md = render(payload)
    if args.out:
        args.out.write_text(md, encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(run())
