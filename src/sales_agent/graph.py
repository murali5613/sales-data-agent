"""LangGraph SQL analytics agent with step limit, cost cap, semantic layer, and JSONL tracing."""

from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from sales_agent.calculator import safe_calculate
from sales_agent.config import LOGS_DIR, MAX_AGENT_STEPS, MAX_COST_USD
from sales_agent.db import ReadOnlyDatabase
from sales_agent.llm_client import LLMClient
from sales_agent.semantic_layer import METRIC_DEFINITIONS, lookup_metric


class AgentState(TypedDict, total=False):
    trace_id: str
    question: str
    sql_hint: str
    steps: int
    max_steps: int
    cost_usd: float
    max_cost_usd: float
    status: str
    metrics_found: list[dict[str, Any]]
    schema_tables: list[str]
    schema_ddl: str
    sql_query: str
    sql_result: dict[str, Any]
    sql_error: str | None
    calculation: dict[str, Any] | None
    answer: str
    tool_logs: list[dict[str, Any]]
    use_semantic_guardrails: bool


def _extract_sql(text: str) -> str:
    # Strip reasoning blocks emitted by local thinking models (e.g. Qwen <think>...</think>)
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    match = re.search(r"```(?:sql)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return cleaned


def _log_tool(state: AgentState, tool: str, tool_input: Any, output_preview: Any, ok: bool = True, latency_ms: float = 0.0) -> None:
    logs = state.setdefault("tool_logs", [])
    logs.append({
        "step": state.get("steps", 0),
        "tool": tool,
        "input": tool_input,
        "ok": ok,
        "latency_ms": round(latency_ms, 2),
        "output_preview": str(output_preview)[:280],
    })


def build_agent_graph(
    db: ReadOnlyDatabase | None = None,
    llm: LLMClient | None = None,
    log_path: Path | None = None,
):
    database = db or ReadOnlyDatabase()
    client = llm or LLMClient()
    trace_file = log_path or (LOGS_DIR / "tool_traces.jsonl")
    trace_file.parent.mkdir(parents=True, exist_ok=True)

    def node_inspect_schema_and_metrics(state: AgentState) -> AgentState:
        state["steps"] = state.get("steps", 0) + 1
        t0 = time.perf_counter()
        tables = database.list_tables()
        _log_tool(state, "list_tables", {}, tables, ok=True, latency_ms=(time.perf_counter() - t0) * 1000)
        state["schema_tables"] = tables

        # Include full table + column schemas so the LLM can write accurate SQL
        ddl_lines = []
        for tbl in tables:
            info = database.describe_table(tbl)
            cols = ", ".join(f"{c['name']} {c['type']}" for c in info["columns"])
            ddl_lines.append(f"- {tbl} ({cols}) [~{info['row_count']} rows]")
        state["schema_ddl"] = "\n".join(ddl_lines)

        if state.get("use_semantic_guardrails", True):
            t1 = time.perf_counter()
            found = lookup_metric(state["question"])
            matches = found.get("matches", [])
            if not matches and "metric_key" in found:
                matches = [found]
            state["metrics_found"] = matches
            _log_tool(
                state,
                "lookup_metric",
                {"query": state["question"]},
                [m.get("metric_key") for m in matches],
                ok=True,
                latency_ms=(time.perf_counter() - t1) * 1000,
            )
        else:
            state["metrics_found"] = []
        return state

    def node_generate_sql(state: AgentState) -> AgentState:
        state["steps"] = state.get("steps", 0) + 1
        if state["steps"] > state["max_steps"]:
            state["status"] = "step_limit_exceeded"
            return state
        if state["cost_usd"] >= state["max_cost_usd"]:
            state["status"] = "cost_cap_exceeded"
            return state

        metric_ctx = ""
        if state.get("metrics_found"):
            metric_ctx = "\n".join(
                f"- {m['name']}: {m['sql_formula']} | CAVEAT: {m['caveat']}"
                for m in state["metrics_found"]
            )
        else:
            metric_ctx = "None looked up."

        err_ctx = f"\nPrevious SQL failed with error: {state['sql_error']}. Fix it." if state.get("sql_error") else ""

        system = (
            "You are a precise SQLite analytics engineer for the Olist e-commerce database. "
            "Write ONE read-only SELECT or WITH query answering the user's question.\n"
            f"Database schema:\n{state.get('schema_ddl', ', '.join(state.get('schema_tables', [])))}\n\n"
            f"Canonical metric rules:\n{metric_ctx}\n"
            "Return only SQL inside a ```sql``` block."
        )
        prompt = f"Question: {state['question']}{err_ctx}"

        # Offline mock mode requires an explicit sql_hint (used only in unit tests).
        # Never fabricate a default query when no LLM key is configured.
        fallback_text = f"```sql\n{state['sql_hint']}\n```" if state.get("sql_hint") else ""
        t0 = time.perf_counter()
        try:
            resp = client.complete(system=system, prompt=prompt, fallback_text=fallback_text)
        except RuntimeError as exc:
            state["sql_error"] = str(exc)
            state["status"] = "llm_unavailable"
            _log_tool(state, "llm_generate_sql", {"model": client.model_name}, str(exc), ok=False)
            return state
        state["cost_usd"] = round(state.get("cost_usd", 0.0) + resp.cost_usd, 6)
        sql = _extract_sql(resp.text)
        state["sql_query"] = sql
        _log_tool(
            state,
            "llm_generate_sql",
            {"model": resp.model, "tokens_in": resp.input_tokens, "tokens_out": resp.output_tokens, "cost_usd": resp.cost_usd},
            sql,
            ok=True,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
        return state

    def node_execute_sql(state: AgentState) -> AgentState:
        state["steps"] = state.get("steps", 0) + 1
        if state.get("status") in {"step_limit_exceeded", "cost_cap_exceeded", "llm_unavailable"}:
            return state
        if state["steps"] > state["max_steps"]:
            state["status"] = "step_limit_exceeded"
            return state

        sql = state.get("sql_query", "")
        try:
            res = database.execute_query(sql)
            state["sql_result"] = res
            state["sql_error"] = None
            state["status"] = "sql_ok"
            _log_tool(
                state,
                "execute_readonly_sql",
                {"sql": sql},
                {"row_count": res["row_count"], "sample": res["rows"][:2]},
                ok=True,
                latency_ms=res["latency_ms"],
            )
        except (sqlite3.Error, ValueError, OSError) as exc:
            state["sql_error"] = str(exc)
            state["sql_result"] = {}
            state["status"] = "sql_error"
            _log_tool(state, "execute_readonly_sql", {"sql": sql}, str(exc), ok=False)
        return state

    def node_synthesize(state: AgentState) -> AgentState:
        state["steps"] = state.get("steps", 0) + 1
        status = state.get("status", "unknown")
        if status == "step_limit_exceeded":
            state["answer"] = f"Stopped: reached step limit ({state['max_steps']} steps) before completing query."
        elif status == "cost_cap_exceeded":
            state["answer"] = f"Stopped: reached cost cap (${state['max_cost_usd']:.4f}) before completing query."
        elif status == "llm_unavailable":
            state["answer"] = f"Cannot answer without an LLM API key: {state.get('sql_error')}"
        elif status == "sql_error":
            state["answer"] = f"Query failed after validation/retries: {state.get('sql_error')}"
        else:
            rows = state.get("sql_result", {}).get("rows", [])
            if not rows:
                state["answer"] = "Query succeeded and returned 0 matching rows."
            elif len(rows) == 1 and len(rows[0]) == 1:
                k, v = next(iter(rows[0].items()))
                state["answer"] = f"{k}: {v:,.2f}" if isinstance(v, (int, float)) else f"{k}: {v}"
            else:
                preview = json.dumps(rows[:5], ensure_ascii=False)
                state["answer"] = f"Returned {len(rows)} row(s). Top results: {preview}"
            state["status"] = "completed"

        # Optional deterministic calculation check for single-row ratio tuples
        rows = state.get("sql_result", {}).get("rows", [])
        if rows and len(rows) == 1 and "numerator" in rows[0] and "denominator" in rows[0]:
            num, den = rows[0]["numerator"], rows[0]["denominator"]
            if isinstance(num, (int, float)) and isinstance(den, (int, float)) and den != 0:
                pct = safe_calculate(f"({num} / {den}) * 100")
                state["calculation"] = {"pct": pct}
                _log_tool(state, "calculate", f"({num}/{den})*100", pct, ok=True)

        # Persist structured JSONL trace
        trace_record = {
            "trace_id": state.get("trace_id"),
            "question": state.get("question"),
            "status": state.get("status"),
            "steps": state.get("steps"),
            "cost_usd": state.get("cost_usd"),
            "sql": state.get("sql_query"),
            "tool_logs": state.get("tool_logs", []),
        }
        with trace_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(trace_record, ensure_ascii=False) + "\n")
        return state

    def route_after_exec(state: AgentState) -> str:
        can_retry = (
            state.get("status") == "sql_error"
            and state.get("steps", 0) + 1 <= state.get("max_steps", MAX_AGENT_STEPS)
            and state.get("cost_usd", 0.0) < state.get("max_cost_usd", MAX_COST_USD)
            and state.get("use_semantic_guardrails", True)
        )
        return "retry" if can_retry else "synthesize"

    workflow = StateGraph(AgentState)
    workflow.add_node("inspect", node_inspect_schema_and_metrics)
    workflow.add_node("generate_sql", node_generate_sql)
    workflow.add_node("execute_sql", node_execute_sql)
    workflow.add_node("synthesize", node_synthesize)

    workflow.set_entry_point("inspect")
    workflow.add_edge("inspect", "generate_sql")
    workflow.add_edge("generate_sql", "execute_sql")
    workflow.add_conditional_edges(
        "execute_sql",
        route_after_exec,
        {"retry": "generate_sql", "synthesize": "synthesize"},
    )
    workflow.add_edge("synthesize", END)
    return workflow.compile()


def ask(
    question: str,
    sql_hint: str = "",
    max_steps: int = MAX_AGENT_STEPS,
    max_cost_usd: float = MAX_COST_USD,
    use_semantic_guardrails: bool = True,
    db: ReadOnlyDatabase | None = None,
    llm: LLMClient | None = None,
    log_path: Path | None = None,
) -> AgentState:
    graph = build_agent_graph(db=db, llm=llm, log_path=log_path)
    initial: AgentState = {
        "trace_id": str(uuid.uuid4())[:8],
        "question": question,
        "sql_hint": sql_hint,
        "steps": 0,
        "max_steps": max_steps,
        "cost_usd": 0.0,
        "max_cost_usd": max_cost_usd,
        "status": "started",
        "tool_logs": [],
        "use_semantic_guardrails": use_semantic_guardrails,
    }
    return graph.invoke(initial)


__all__ = ["METRIC_DEFINITIONS", "AgentState", "ask", "build_agent_graph"]
