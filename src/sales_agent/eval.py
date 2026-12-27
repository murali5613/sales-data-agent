"""40-question live LLM SQL benchmark (no semantic hints vs with semantic hints).

IMPORTANT: This benchmark requires a real LLM API key (GEMINI_API_KEY, OPENAI_API_KEY,
or ANTHROPIC_API_KEY). It never fabricates scores using offline pre-written queries.

Usage:
    # Verify all 40 ground-truth SQL queries execute cleanly on olist.db:
    PYTHONPATH=src python -m sales_agent.eval --verify-gold

    # Run the real live LLM benchmark (rate-limit safe, auto-checkpoints every question):
    GEMINI_API_KEY="your-key" GEMINI_MODEL="gemini-3.6-flash" PYTHONPATH=src python -m sales_agent.eval --delay 6.5

    # Resume a paused or rate-limited run without re-spending completed questions:
    GEMINI_API_KEY="your-key" GEMINI_MODEL="gemini-3.6-flash" PYTHONPATH=src python -m sales_agent.eval --resume --delay 6.5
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


def values_match(expected: Any, actual: Any, rel_tol: float = 0.015, allow_extra_cols: bool = True) -> bool:
    if expected is None or actual is None:
        return expected == actual
    if allow_extra_cols and isinstance(actual, list) and len(actual) == 1 and isinstance(actual[0], dict):
        # Accept when the LLM returns the right scalar alongside helpful context columns
        return any(values_match(expected, v, rel_tol=rel_tol, allow_extra_cols=False) for v in actual[0].values())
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
            all(values_match(e.get(k), a.get(k), rel_tol=rel_tol, allow_extra_cols=False) for k in e)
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


def _summarize(
    model: str,
    provider: str,
    total_questions: int,
    no_hints: dict[str, dict[str, Any]],
    with_hints: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    list_a = [no_hints[k] for k in sorted(no_hints)]
    list_b = [with_hints[k] for k in sorted(with_hints)]

    def stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        answered = [r for r in rows if r["status"] != "llm_unavailable"]
        passed_fair = sum(1 for r in answered if r.get("passed_fair", r["passed"]))
        passed_strict = sum(1 for r in answered if r.get("passed_strict", r["passed"]))
        api_errors = len(rows) - len(answered)
        return {
            "passed_fair": passed_fair,
            "fair_accuracy_pct": round(100.0 * passed_fair / total_questions, 1),
            "passed_strict_single_col": passed_strict,
            "strict_accuracy_pct": round(100.0 * passed_strict / total_questions, 1),
            "answered": len(answered),
            "api_errors": api_errors,
            "accuracy_of_answered_pct": round(100.0 * passed_fair / len(answered), 1) if answered else 0.0,
        }

    total_cost = sum(r.get("cost_usd", 0.0) or 0.0 for r in list_a + list_b)
    return {
        "model": model,
        "provider": provider,
        "total_questions": total_questions,
        "total_cost_usd": round(total_cost, 5),
        "without_semantic_hints": stats(list_a),
        "with_semantic_hints": stats(list_b),
        "details_without_hints": list_a,
        "details_with_hints": list_b,
    }


def _eval_one(
    qid: str,
    question: str,
    gold_out: Any,
    use_hints: bool,
    db: ReadOnlyDatabase,
    llm: LLMClient,
    trace_path: Path,
) -> dict[str, Any]:
    s = ask(
        question=question,
        use_semantic_guardrails=use_hints,
        db=db,
        llm=llm,
        log_path=trace_path,
    )
    act = _first_scalar(s.get("sql_result", {})) if s.get("status") == "completed" else None
    ok_strict = s.get("status") == "completed" and values_match(gold_out, act, allow_extra_cols=False)
    ok_fair = s.get("status") == "completed" and values_match(gold_out, act, allow_extra_cols=True)
    return {
        "id": qid,
        "question": question,
        "passed": ok_fair,
        "passed_fair": ok_fair,
        "passed_strict": ok_strict,
        "status": s.get("status"),
        "sql": s.get("sql_query"),
        "expected": gold_out,
        "actual": act,
        "error": s.get("sql_error"),
        "steps": s.get("steps"),
        "cost_usd": s.get("cost_usd"),
    }


def run_benchmark(
    questions_path: Path | None = None,
    provider: str | None = None,
    delay_sec: float = 6.5,
    resume: bool = False,
) -> dict[str, Any]:
    """Run live LLM SQL generation across all 40 questions with checkpointing and pacing."""
    llm = LLMClient(provider=provider)
    if llm.provider == "offline":
        raise RuntimeError(
            "Refusing to run benchmark without a live LLM API key. "
            "Set GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY first "
            "(or pass --verify-gold to only check ground-truth SQL execution)."
        )

    q_path = questions_path or (EVAL_DIR / "questions_40.json")
    out_path = EVAL_DIR / "live_results_summary.json"
    questions = json.loads(q_path.read_text())
    db = ReadOnlyDatabase()

    no_hints_trace = LOGS_DIR / "eval_no_hints_traces.jsonl"
    with_hints_trace = LOGS_DIR / "eval_with_hints_traces.jsonl"

    no_hints: dict[str, dict[str, Any]] = {}
    with_hints: dict[str, dict[str, Any]] = {}
    if resume and out_path.exists():
        prev = json.loads(out_path.read_text())
        for r in prev.get("details_without_hints", []):
            if r.get("status") != "llm_unavailable":
                no_hints[r["id"]] = r
        for r in prev.get("details_with_hints", []):
            if r.get("status") != "llm_unavailable":
                with_hints[r["id"]] = r
        print(f"Resuming: kept {len(no_hints)} no-hint and {len(with_hints)} with-hint completed answers.", flush=True)
    else:
        for p in (no_hints_trace, with_hints_trace):
            if p.exists():
                p.unlink()

    consecutive_api_fails = 0
    for item in questions:
        qid = item["id"]
        question = item["question"]
        gold_out = _first_scalar(db.execute_query(item["gold_sql"]))

        need_a = qid not in no_hints
        need_b = qid not in with_hints
        if not need_a and not need_b:
            continue

        if need_a:
            no_hints[qid] = _eval_one(qid, question, gold_out, False, db, llm, no_hints_trace)
            if delay_sec > 0 and need_b:
                time.sleep(delay_sec)
        if need_b:
            with_hints[qid] = _eval_one(qid, question, gold_out, True, db, llm, with_hints_trace)

        ra, rb = no_hints[qid], with_hints[qid]
        print(
            f"  [{qid}] no_hints={ra['status']}({'PASS' if ra['passed'] else 'FAIL'}) | "
            f"with_hints={rb['status']}({'PASS' if rb['passed'] else 'FAIL'})",
            flush=True,
        )

        # Checkpoint progress after every question
        summary = _summarize(llm.model_name, llm.provider, len(questions), no_hints, with_hints)
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

        if ra["status"] == "llm_unavailable" and rb["status"] == "llm_unavailable":
            consecutive_api_fails += 1
            if consecutive_api_fails >= 3:
                print(
                    "\nStopped early after 3 consecutive API failures (quota/rate limit). "
                    "Progress is saved — re-run with `--resume --delay 10` later.",
                    flush=True,
                )
                break
        else:
            consecutive_api_fails = 0

        if delay_sec > 0:
            time.sleep(delay_sec)

    summary = _summarize(llm.model_name, llm.provider, len(questions), no_hints, with_hints)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({
        "model": summary["model"],
        "total_questions": summary["total_questions"],
        "without_semantic_hints": summary["without_semantic_hints"],
        "with_semantic_hints": summary["with_semantic_hints"],
        "total_cost_usd": summary["total_cost_usd"],
    }, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Sales Data Agent 40-question SQL benchmark.")
    parser.add_argument("--verify-gold", action="store_true", help="Only verify ground-truth SQL runs on olist.db")
    parser.add_argument("--provider", default=None, help="Override LLM provider (gemini/openai/anthropic)")
    parser.add_argument("--delay", type=float, default=6.5, help="Seconds to wait between LLM calls (default 6.5s)")
    parser.add_argument("--resume", action="store_true", help="Resume from saved live_results_summary.json")
    args = parser.parse_args()
    if args.verify_gold:
        verify_gold_queries()
    else:
        run_benchmark(provider=args.provider, delay_sec=args.delay, resume=args.resume)


if __name__ == "__main__":
    main()
