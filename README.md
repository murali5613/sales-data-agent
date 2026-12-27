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
- **Provider-Agnostic LLM Adapter:** Supports **local OpenAI-compatible servers** (LM Studio / Ollama / llama.cpp — strips Qwen `<think>...</think>` blocks), Gemini (header auth `x-goog-api-key`, default `gemini-3.6-flash`, 429 retry/backoff), OpenAI (`gpt-4o-mini`), and Anthropic (`claude-3-5-haiku-latest`). Without a configured LLM, the agent refuses to fabricate a query (`llm_unavailable`).

## Real Live-LLM 40-Question Benchmark (Local Qwen 4 35B)

Evaluated live with **zero pre-written SQL hints** and **0 API errors** against the full **99,441-order** `olist.db` SQLite database using local **`qwen4-35b-a3b-gsq-rco-iq3_xxs`** (`http://127.0.0.1:8080/v1`, **\$0.00 cost**):

| Condition | Fair Scalar-in-Row Match | Strict Single-Column Match | API Errors |
| --- | ---: | ---: | ---: |
| **Without MCP Semantic Hints** | **33 / 40 (82.5%)** | 17 / 40 (42.5%) | 0 |
| **With MCP Semantic Hints** | **37 / 40 (92.5%)** | 24 / 40 (60.0%) | 0 |
| **Improvement from Semantic Layer** | **+4 (+10.0 pp)** | **+7 (+17.5 pp)** | — |

*(Raw SQL outputs for all 80 live runs are saved in `eval/live_results_summary.json`. Strict single-column scoring penalizes extra helpful columns like returning `total_orders` alongside `average_order_value`; fair scalar-in-row scoring checks whether the exact expected scalar appears in the returned 1-row result.)*

### Real Failures Fixed by MCP Semantic Hints (from live JSONL logs)
- **`Q07` (unique customers):** Without hints, counted `customer_id` (`96,478`, regenerated per order) → **with hints, fixed to `customer_unique_id` (`93,358`)**.
- **`Q39` (3+ repeat customers):** Without hints, returned **`0`** (wrong customer key) → **with hints, fixed to `228`**.
- **`Q10` (cancellation rate):** Without hints, included non-`canceled` rows (`1.24%` / `1,234`) → **with hints, fixed to `0.63%`**.
- **`Q18` (category GMV):** Without hints, omitted freight/delivered filter (`R$ 1.26M`) → **with hints, fixed to `R$ 1.41M`**.
- **`Q28` (RJ late delivery rate):** Without hints, returned `0` rows → **with hints, fixed to `13.47%`**.

### Remaining 3 Failures (with hints)
- **`Q19` & `Q38` (`Sao Paulo (SP)`):** Model filtered `customer_city = 'sao paulo' AND customer_state = 'SP'` (`13.67%` / `R$ 2.11M`) instead of state-wide `customer_state = 'SP'` (`37.42%` / `R$ 5.77M`).
- **`Q40` (ambiguous wording):** "median-like freight-to-price ratio" — model computed the true median (`23.18%`) while the ground-truth SQL computed ratio-of-sums (`16.63%`).

## How to Reproduce

```bash
pip install -r requirements.txt

# Verify all 40 ground-truth SQL queries execute cleanly on olist.db
PYTHONPATH=src python -m sales_agent.eval --verify-gold

# Local OpenAI-compatible server (LM Studio / Ollama / llama.cpp)
LOCAL_LLM_BASE_URL="http://127.0.0.1:8080/v1" \
LOCAL_LLM_MODEL="qwen4-35b-a3b-gsq-rco-iq3_xxs" \
PYTHONPATH=src python -m sales_agent.eval --delay 0

# Or hosted Gemini (resumable + 429 backoff)
GEMINI_API_KEY="your-key" GEMINI_MODEL="gemini-3.6-flash" \
PYTHONPATH=src python -m sales_agent.eval --delay 6.5

# Run unit & security tests
PYTHONPATH=src pytest -v
```
