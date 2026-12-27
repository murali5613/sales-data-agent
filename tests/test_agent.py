"""LangGraph agent execution tests (step limit, cost cap, semantic lookup)."""

import sqlite3
from pathlib import Path

from sales_agent.db import ReadOnlyDatabase
from sales_agent.graph import ask
from sales_agent.llm_client import LLMClient
from sales_agent.semantic_layer import lookup_metric


def _build_mini_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "mini.db"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE orders (order_id TEXT, order_status TEXT)")
    conn.execute("INSERT INTO orders VALUES ('1', 'delivered'), ('2', 'delivered'), ('3', 'canceled')")
    conn.commit()
    conn.close()
    return db_file


def test_agent_answers_question_and_logs_trace(tmp_path: Path):
    db = ReadOnlyDatabase(_build_mini_db(tmp_path))
    trace = tmp_path / "trace.jsonl"
    state = ask(
        question="How many delivered orders?",
        sql_hint="SELECT COUNT(*) AS delivered FROM orders WHERE order_status = 'delivered'",
        db=db,
        llm=LLMClient(provider="offline"),
        log_path=trace,
    )
    assert state["status"] == "completed"
    assert state["sql_result"]["rows"] == [{"delivered": 2}]
    assert trace.exists() and len(trace.read_text().strip().splitlines()) == 1


def test_agent_enforces_step_limit(tmp_path: Path):
    db = ReadOnlyDatabase(_build_mini_db(tmp_path))
    trace = tmp_path / "trace.jsonl"
    state = ask(
        question="How many delivered orders?",
        max_steps=1,
        db=db,
        llm=LLMClient(provider="offline"),
        log_path=trace,
    )
    assert state["status"] == "step_limit_exceeded"


def test_semantic_layer_finds_gmv_caveat():
    info = lookup_metric("gmv")
    assert info["metric_key"] == "gmv"
    assert "fan-out" in info["caveat"].lower()


def test_offline_without_hint_does_not_fabricate_query(tmp_path: Path):
    db = ReadOnlyDatabase(_build_mini_db(tmp_path))
    trace = tmp_path / "trace.jsonl"
    state = ask(
        question="What is total GMV in Sao Paulo?",
        db=db,
        llm=LLMClient(provider="offline"),
        log_path=trace,
    )
    assert state["status"] == "llm_unavailable"
    assert "No LLM configured" in state["answer"]


def test_benchmark_refuses_offline_mode():
    import pytest

    from sales_agent.eval import run_benchmark

    with pytest.raises(RuntimeError, match="live LLM API key"):
        run_benchmark(provider="offline")


def test_extract_sql_strips_qwen_think_tags():
    from sales_agent.graph import _extract_sql

    raw = "<think>First join orders and customers.</think>\n```sql\nSELECT COUNT(*) FROM orders\n```"
    assert _extract_sql(raw) == "SELECT COUNT(*) FROM orders"
