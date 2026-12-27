"""40-question live LLM SQL benchmark (no semantic hints vs with semantic hints).

IMPORTANT: This benchmark requires a real LLM API key (GEMINI_API_KEY, OPENAI_API_KEY,
or ANTHROPIC_API_KEY). It never fabricates scores using offline pre-written queries.

Usage:
    # Verify all 40 ground-truth SQL queries execute cleanly on olist.db:
    PYTHONPATH=src python -m sales_agent.eval --verify-gold

    # Run the real live LLM benchmark:
    export GEMINI_API_KEY="your-key"
    export GEMINI_MODEL="gemini-3.6-flash"
    PYTHONPATH=src python -m sales_agent.eval
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from sales_agent.config import EVAL_DIR, LOGS_DIR
from sales_agent.db import ReadOnlyDatabase
from sales_agent.graph import ask
from sales_agent.llm_client import LLMClient


def _first_scalar(res: dict[str, Any]) -> Any:
    rows = res.get("rows", [])
    if not rows:
        return None
    if len(rows) == 1 and len(rows[0]) == 1:
        return next(iter(rows[0].values()))
    return rows


def values_match(expected: Any, actual: Any, rel_tol: float = 0.015) -> bool:
    if expected is None or actual is None:
        return expected == actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if expected == 0:
            return abs(actual) < 1e-6
        return math.isclose(float(expected), float(actual), rel_tol=rel_tol, abs_tol=0.05)
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.strip().lower() == actual.strip().lower()
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return False
        return all(
            all(values_match(e.get(k), a.get(k), rel_tol=rel_tol) for k in e)
            for e, a in zip(expected, actual)
        )
    return expected == actual


def verify_gold_queries(questions_path: Path | None = None) -> dict[str, Any]:
    """Execute all 40 ground-truth SQL queries to verify benchmark integrity."""
    q_path = questions_path or (EVAL_DIR / "questions_40.json")
    questions = json.loads(q_path.read_text())
    db = ReadOnlyDatabase()
    ok = 0
    errors = []
    for item in questions:
        try:
            res = db.execute_query(item["gold_sql"])
            if res["row_count"] >= 1:
                ok += 1
            else:
                errors.append({"id": item["id"], "error": "empty result"})
        except Exception as exc:  # noqa: BLE001
            errors.append({"id": item["id"], "error": str(exc)})
    report = {"total": len(questions), "valid": ok, "errors": errors}
    print(json.dumps(report, indent=2))
    return report


def run_benchmark(questions_path: Path | None = None, provider: str | None = None) -> dict[str, Any]:
    """Run live LLM SQL generation across all 40 questions with and without semantic hints."""
    llm = LLMClient(provider=provider)
    if llm.provider == "offline":
        raise RuntimeError(
            "Refusing to run benchmark without a live LLM API key. "
            "Set GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY first "
            "(or pass --verify-gold to only check ground-truth SQL execution)."
        )

    q_path = questions_path or (EVAL_DIR / "questions_40.json")
    questions = json.loads(q_path.read_text())
    db = ReadOnlyDatabase()

    no_hints_trace = LOGS_DIR / "eval_no_hints_traces.jsonl"
    with_hints_trace = LOGS_DIR / "eval_with_hints_traces.jsonl"
    for p in (no_hints_trace, with_hints_trace):
        if p.exists():
            p.unlink()

    results_no_hints = []
    results_with_hints = []
    total_cost = 0.0

    for item in questions:
        qid = item["id"]
        question = item["question"]
        gold_out = _first_scalar(db.execute_query(item["gold_sql"]))

        # Condition A: live LLM without semantic metric lookup
        s_a = ask(
            question=question,
            use_semantic_guardrails=False,
            db=db,
            llm=llm,
            log_path=no_hints_trace,
        )
        total_cost += s_a.get("cost_usd", 0.0)
        act_a = _first_scalar(s_a.get("sql_result", {})) if s_a.get("status") == "completed" else None
        ok_a = s_a.get("status") == "completed" and values_match(gold_out, act_a)
        results_no_hints.append({
            "id": qid,
            "question": question,
            "passed": ok_a,
            "status": s_a.get("status"),
            "sql": s_a.get("sql_query"),
            "expected": gold_out,
            "actual": act_a,
            "error": s_a.get("sql_error"),
            "steps": s_a.get("steps"),
            "cost_usd": s_a.get("cost_usd"),
        })

        # Condition B: live LLM with MCP semantic metric lookup & retry on SQL error
        s_b = ask(
            question=question,
            use_semantic_guardrails=True,
            db=db,
            llm=llm,
            log_path=with_hints_trace,
        )
        total_cost += s_b.get("cost_usd", 0.0)
        act_b = _first_scalar(s_b.get("sql_result", {})) if s_b.get("status") == "completed" else None
        ok_b = s_b.get("status") == "completed" and values_match(gold_out, act_b)
        results_with_hints.append({
            "id": qid,
            "question": question,
            "passed": ok_b,
            "status": s_b.get("status"),
            "sql": s_b.get("sql_query"),
            "expected": gold_out,
            "actual": act_b,
            "error": s_b.get("sql_error"),
            "steps": s_b.get("steps"),
            "cost_usd": s_b.get("cost_usd"),
        })
        print(f"  [{qid}] no_hints={s_a.get('status')}({'PASS' if ok_a else 'FAIL'}) | with_hints={s_b.get('status')}({'PASS' if ok_b else 'FAIL'})", flush=True)
        # Abort early if provider is down/rate-limiting on the first 2 questions instead of scoring 0/40
        if qid == "Q02" and all(r["status"] == "llm_unavailable" for r in results_no_hints):
            raise RuntimeError(
                f"Aborting benchmark: LLM endpoint unavailable on Q01–Q02 ({results_no_hints[0]['error']}). "
                "Try again shortly or switch GEMINI_MODEL."
            )
        time.sleep(0.35)

    n = len(questions)
    passed_a = sum(1 for r in results_no_hints if r["passed"])
    passed_b = sum(1 for r in results_with_hints if r["passed"])

    summary = {
        "model": llm.model_name,
        "provider": llm.provider,
        "total_questions": n,
        "total_cost_usd": round(total_cost, 5),
        "without_semantic_hints": {"passed": passed_a, "accuracy_pct": round(100.0 * passed_a / n, 1)},
        "with_semantic_hints": {"passed": passed_b, "accuracy_pct": round(100.0 * passed_b / n, 1)},
        "details_without_hints": results_no_hints,
        "details_with_hints": results_with_hints,
    }
    (EVAL_DIR / "live_results_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({
        "model": summary["model"],
        "total_questions": n,
        "without_semantic_hints": summary["without_semantic_hints"],
        "with_semantic_hints": summary["with_semantic_hints"],
        "total_cost_usd": summary["total_cost_usd"],
    }, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Sales Data Agent 40-question SQL benchmark.")
    parser.add_argument("--verify-gold", action="store_true", help="Only verify ground-truth SQL runs on olist.db")
    parser.add_argument("--provider", default=None, help="Override LLM provider (gemini/openai/anthropic)")
    args = parser.parse_args()
    if args.verify_gold:
        verify_gold_queries()
    else:
        run_benchmark(provider=args.provider)


if __name__ == "__main__":
    main()
