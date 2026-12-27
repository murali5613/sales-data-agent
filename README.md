# Sales Data Agent (LangGraph + MCP + SQL)

A tool-using analytics agent built with **LangGraph** and the **Model Context Protocol (MCP)** (`mcp>=1.0,<2`) that answers plain-English business questions over **99,441 Olist e-commerce orders** by inspecting full table/column schemas, looking up canonical metric definitions, generating read-only SQL via a live LLM, and logging structured JSONL tool-call traces.

## Guardrails & Architecture

```text
Question -> [Inspect Full Table+Column Schema & Metric Lookup] -> [LLM Generates SQL] -> [Read-Only SQL Guard & Execute]
                                                                          ^                          |
                                                                          |--- retry (step/cost ok) -+ (on SQL error)
                                                                                                     v
                                                                                           [Calculate & Synthesize + JSONL Trace]
```

- **MCP Server (`sales_agent.mcp_server`):** Exposes 5 tools via `FastMCP` (`mcp>=1.0,<2` pinned since `mcp 2.x` renamed `FastMCP` to `MCPServer`) — `list_tables`, `describe_table`, `lookup_metric`, `execute_readonly_sql`, and `calculate` (AST-based safe arithmetic, no `eval`).
- **Full Schema Grounding:** Passes complete table + column definitions (`describe_table`) and approximate row counts into the SQL-generation prompt (not bare table names).
- **Read-Only Database Enforcement:** Opens SQLite in URI `?mode=ro`, sets `PRAGMA query_only = ON`, blocks DDL/DML/ATTACH/PRAGMA/comments/multi-statement queries, and caps rows at 200.
- **Step & Cost Caps:** Hard `MAX_AGENT_STEPS = 6` and `MAX_COST_USD = $0.05` per question.
- **Provider-Agnostic LLM Adapter:** Supports **local OpenAI-compatible servers** (LM Studio / Ollama / llama.cpp — strips Qwen `<think>...</think>` blocks), Gemini (header auth `x-goog-api-key`, default `gemini-3.6-flash`, 429 retry/backoff), OpenAI (`gpt-4o-mini`), and Anthropic (`claude-haiku-5-5`). Without a configured LLM, the agent refuses to fabricate a query (`llm_unavailable`).

## Real Live-LLM 40-Question Benchmark (Local Qwen 4 35B)

Evaluated live with **zero pre-written SQL hints** and **0 API errors** against the full **99,441-order** `olist.db` SQLite database using local **`qwen4-35b-a3b-gsq-rco-iq3_xxs`** (`http://127.0.0.1:8080/v1`, **\$0.00 cost**).

After fixing the calendar-date comparison bug (`date(order_delivered_customer_date) > date(order_estimated_delivery_date)`) in `semantic_layer.py` and Q09/Q28–Q30 gold queries (since `order_estimated_delivery_date` is stored at `00:00:00`), the saved 80 live SQL outputs re-score as:

| Condition | Fair Scalar-in-Row Match | Strict Single-Column Match | API Errors |
| --- | ---: | ---: | ---: |
| **Without semantic hints** | **31 / 40 (77.5%)** | 17 / 40 (42.5%) | 0 |
| **With semantic hints** *(in-process lookup)* | **34 / 40 (85.0%)** | 24 / 40 (60.0%) | 0 |
| **Gain from semantic hints** | **+3 (+7.5 pp)** | **+7 (+17.5 pp)** | — |

> **Re-run note:** The 80 saved SQL outputs in `eval/live_results_summary.json` were generated *before* the `date()` rule was added to `semantic_layer.py`, so Q09, Q28, and Q29 returned the older raw-timestamp values (`8.11%`, `13.47%`, `2.567` vs calendar-date `6.77%`, `12.11%`, `2.272`). Re-running `python -m sales_agent.eval --delay 0` against local Qwen will reflect the updated rule.

### Real Failures Fixed by Semantic Hints (from live JSONL logs)
- **`Q07` & `Q39` (`customer_id` vs `customer_unique_id`):** Fixed unique customers (`96,478 → 93,358`) and 3+ repeat customers (`0 → 228`).
- **`Q10` (cancellation rate):** Fixed status filter (`1.24% → 0.63%`).
- **`Q18` (category GMV):** Fixed missing freight/delivered filter (`R$ 1.26M → R$ 1.41M`).

### How to Reproduce

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m sales_agent.eval --verify-gold

# Local OpenAI-compatible server (LM Studio / Ollama / llama.cpp)
LOCAL_LLM_BASE_URL="http://127.0.0.1:8080/v1" \
LOCAL_LLM_MODEL="qwen4-35b-a3b-gsq-rco-iq3_xxs" \
PYTHONPATH=src python -m sales_agent.eval --delay 0

# Run unit & security tests
PYTHONPATH=src pytest -v
```
