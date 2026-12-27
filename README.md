# Sales Data Agent (LangGraph + MCP + SQL)

A tool-using analytics agent built with **LangGraph** and the **Model Context Protocol (MCP)** that answers plain-English business questions over **99,441 Olist e-commerce orders** by inspecting full table/column schemas, looking up canonical metric definitions, generating read-only SQL via a live LLM, and logging structured JSONL tool-call traces.

## Guardrails & Architecture

```text
Question -> [Inspect Full Table+Column Schema & Metric Lookup] -> [LLM Generates SQL] -> [Read-Only SQL Guard & Execute]
                                                                          ^                          |
                                                                          |--- retry (step/cost ok) -+ (on SQL error)
                                                                                                     v
                                                                                           [Calculate & Synthesize + JSONL Trace]
```

- **MCP Server (`sales_agent.mcp_server`):** Exposes 5 tools via `FastMCP` — `list_tables`, `describe_table`, `lookup_metric`, `execute_readonly_sql`, and `calculate` (AST-based safe arithmetic, no `eval`).
- **Full Schema Grounding:** Passes complete table + column definitions (`describe_table`) and approximate row counts into the SQL-generation prompt (not bare table names).
- **Read-Only Database Enforcement:** Opens SQLite in URI `?mode=ro`, sets `PRAGMA query_only = ON`, blocks DDL/DML/ATTACH/PRAGMA/comments/multi-statement queries, and caps rows at 200.
- **Step & Cost Caps:** Hard `MAX_AGENT_STEPS = 6` and `MAX_COST_USD = $0.05` per question.
- **Provider-Agnostic LLM Adapter:** Supports Gemini (default `gemini-3.6-flash`, overridable via `GEMINI_MODEL`; note `gemini-2.0-flash` was retired June 1, 2026), OpenAI (`gpt-4o-mini`), and Anthropic (`claude-3-5-haiku-latest`). Without an API key, the agent explicitly refuses to fabricate a query (`llm_unavailable`).

## 40-Question Benchmark Status

`eval/questions_40.json` contains **40 verified ground-truth SQL questions** (`--verify-gold` confirms all 40 execute cleanly on `olist.db`).

> **Evaluation status:** A previous offline-mode score was removed because offline mode did not run an LLM to generate SQL. `sales_agent.eval` now requires a live API key and refuses to run in offline mode. Run the benchmark below to record real live accuracy with and without semantic metric hints.

### How to Run the Live Benchmark

After building `olist.db` in `ecommerce-delivery-analysis`:

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"
export GEMINI_MODEL="gemini-3.6-flash"   # or e.g. gemini-3.8-flash
PYTHONPATH=src python -m sales_agent.eval --verify-gold   # check all 40 gold SQL queries
PYTHONPATH=src python -m sales_agent.eval                 # runs live LLM: no hints vs with semantic hints
```

Outputs are written to `eval/live_results_summary.json` and `logs/eval_*_traces.jsonl`.

## Running Tests & MCP Server

```bash
PYTHONPATH=src pytest -v
PYTHONPATH=src python -m sales_agent.mcp_server
```
