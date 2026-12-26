# Sales Data Agent (LangGraph + MCP + SQL)

A tool-using analytics agent built with **LangGraph** and the **Model Context Protocol (MCP)** that answers plain-English business questions over **99,441 real Olist e-commerce orders** by looking up canonical metric definitions, writing validated read-only SQL, running safe calculations, and logging structured tool-call traces.

## Guardrails & Architecture

```text
Question -> [Inspect Schema + Semantic Metric Lookup] -> [Generate SQL] -> [Read-Only SQL Guard & Execute]
                                                             ^                          |
                                                             |--- retry (step/cost ok) -+ (on SQL error)
                                                                                        v
                                                                              [Calculate & Synthesize + JSONL Trace]
```

- **MCP Server (`sales_agent.mcp_server`):** Exposes 5 tools via `FastMCP` — `list_tables`, `describe_table`, `lookup_metric`, `execute_readonly_sql`, and `calculate` (AST-based safe arithmetic, no `eval`).
- **Read-Only Database Enforcement:** Opens SQLite in URI `?mode=ro`, sets `PRAGMA query_only = ON`, blocks DDL/DML/ATTACH/PRAGMA/comments/multi-statement queries, and caps rows at 200.
- **Step & Cost Caps:** Hard `MAX_AGENT_STEPS = 6` and `MAX_COST_USD = $0.05` per question.
- **Provider-Agnostic LLM Adapter:** Supports Gemini, OpenAI, and Anthropic via env vars, plus a deterministic offline fallback for CI tests and reproducible benchmarks.

## 40-Question Benchmark & Root-Cause Fix

Evaluated on 40 realistic SQL/business questions verified against ground-truth SQL on the full 99,441-order Olist SQLite database:

| Version | Passed | Accuracy | Failures by Root Cause (from JSONL Tool-Call Logs) |
| --- | ---: | ---: | --- |
| **v1 Baseline** (no semantic layer) | 31 / 40 | 77.5% | `join_fanout_double_counting` (5), `wrong_entity_key` (2), `missing_delivered_filter` (1), `wrong_metric_granularity` (1) |
| **v2 Fixed** (MCP semantic layer + join caveats) | **39 / 40** | **97.5%** | `missing_delivered_filter` (1) |

**Main cause caught in tool-call logs:** Un-aggregated 1-to-many joins across `order_items`, `order_payments`, and `order_reviews` (5 of 9 failures), silently inflating GMV, payment totals, and review counts. Injecting canonical metric formulas, entity-key rules (`customer_unique_id` vs `customer_id`), and pre-aggregation CTE caveats via `lookup_metric` raised accuracy by **+20.0 percentage points** (**31 → 39 / 40**).

## Quickstart

```bash
pip install -r requirements.txt
# Set GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY (or run offline)
PYTHONPATH=src python -m sales_agent.eval
PYTHONPATH=src python -m sales_agent.mcp_server
PYTHONPATH=src pytest -v
```
