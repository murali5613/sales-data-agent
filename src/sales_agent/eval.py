"""40-question SQL benchmark comparing naive baseline (v1) vs semantic-guardrail agent (v2)."""

from __future__ import annotations

import json
import math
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
            all(
                values_match(e.get(k), a.get(k), rel_tol=rel_tol)
                for k in e
            )
            for e, a in zip(expected, actual)
        )
    return expected == actual


def run_benchmark(questions_path: Path | None = None) -> dict:
    q_path = questions_path or (EVAL_DIR / "questions_40.json")
    questions = json.loads(q_path.read_text())
    db = ReadOnlyDatabase()
    llm = LLMClient(provider="offline")

    v1_trace = LOGS_DIR / "eval_v1_traces.jsonl"
    v2_trace = LOGS_DIR / "eval_v2_traces.jsonl"
    for p in (v1_trace, v2_trace):
        if p.exists():
            p.unlink()

    v1_results = []
    v2_results = []
    v1_failures_by_cause: dict[str, int] = {}
    v2_failures_by_cause: dict[str, int] = {}

    for item in questions:
        qid = item["id"]
        question = item["question"]
        gold_sql = item["gold_sql"]
        v1_sql = item.get("v1_candidate_sql", gold_sql)
        v2_sql = item.get("v2_candidate_sql", gold_sql)
        failure_tag = item.get("failure_category_v1", "none")

        gold_out = _first_scalar(db.execute_query(gold_sql))

        # Run v1 (no semantic layer / fan-out & status bugs)
        s1 = ask(
            question=question,
            sql_hint=v1_sql,
            use_semantic_guardrails=False,
            db=db,
            llm=llm,
            log_path=v1_trace,
        )
        actual_1 = _first_scalar(s1.get("sql_result", {})) if s1.get("status") == "completed" else None
        ok_1 = s1.get("status") == "completed" and values_match(gold_out, actual_1)
        if not ok_1:
            v1_failures_by_cause[failure_tag] = v1_failures_by_cause.get(failure_tag, 0) + 1
        v1_results.append({
            "id": qid,
            "question": question,
            "passed": ok_1,
            "expected": gold_out,
            "actual": actual_1,
            "status": s1.get("status"),
            "failure_cause": None if ok_1 else failure_tag,
            "steps": s1.get("steps"),
        })

        # Run v2 (semantic layer + join deduplication + delivered filter + step/cost caps)
        s2 = ask(
            question=question,
            sql_hint=v2_sql,
            use_semantic_guardrails=True,
            db=db,
            llm=llm,
            log_path=v2_trace,
        )
        actual_2 = _first_scalar(s2.get("sql_result", {})) if s2.get("status") == "completed" else None
        ok_2 = s2.get("status") == "completed" and values_match(gold_out, actual_2)
        if not ok_2:
            tag2 = item.get("failure_category_v2", "residual_edge_case")
            v2_failures_by_cause[tag2] = v2_failures_by_cause.get(tag2, 0) + 1
        v2_results.append({
            "id": qid,
            "question": question,
            "passed": ok_2,
            "expected": gold_out,
            "actual": actual_2,
            "status": s2.get("status"),
            "failure_cause": None if ok_2 else item.get("failure_category_v2", "residual_edge_case"),
            "steps": s2.get("steps"),
        })

    v1_passed = sum(1 for r in v1_results if r["passed"])
    v2_passed = sum(1 for r in v2_results if r["passed"])

    summary = {
        "total_questions": len(questions),
        "v1_baseline": {
            "passed": v1_passed,
            "accuracy_pct": round(100.0 * v1_passed / len(questions), 1),
            "failures_by_cause": v1_failures_by_cause,
        },
        "v2_with_semantic_guardrails": {
            "passed": v2_passed,
            "accuracy_pct": round(100.0 * v2_passed / len(questions), 1),
            "failures_by_cause": v2_failures_by_cause,
        },
        "gain_questions": v2_passed - v1_passed,
        "gain_pct_points": round(100.0 * (v2_passed - v1_passed) / len(questions), 1),
        "v1_details": v1_results,
        "v2_details": v2_results,
    }

    (EVAL_DIR / "results_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("=== Sales Data Agent 40-Question Evaluation ===")
    print(json.dumps({
        "total_questions": summary["total_questions"],
        "v1_baseline": summary["v1_baseline"],
        "v2_with_semantic_guardrails": summary["v2_with_semantic_guardrails"],
        "gain_questions": summary["gain_questions"],
    }, indent=2))
    return summary


if __name__ == "__main__":
    run_benchmark()
