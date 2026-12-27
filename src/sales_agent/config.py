"""Configuration for the Sales Data Agent."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_DB = PROJECT_ROOT / "data" / "olist.db"
SIBLING_DB = PROJECT_ROOT.parent / "ecommerce-delivery-analysis" / "data" / "olist.db"
LOGS_DIR = PROJECT_ROOT / "logs"
EVAL_DIR = PROJECT_ROOT / "eval"

# Safety guardrails
MAX_AGENT_STEPS = int(os.getenv("AGENT_MAX_STEPS", "6"))
MAX_COST_USD = float(os.getenv("AGENT_MAX_COST_USD", "0.05"))
MAX_RESULT_ROWS = int(os.getenv("AGENT_MAX_ROWS", "200"))

# Approximate USD cost per 1M tokens (input, output)
# Note: gemini-2.0-flash was retired on June 1, 2026; default is gemini-3.6-flash.
MODEL_PRICING_PER_1M = {
    "gemini-3.6-flash": (0.15, 0.60),
    "gemini-3.8-flash": (0.15, 0.60),
    "gpt-4o-mini": (0.15, 0.60),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "offline-mock": (0.00, 0.00),
}


def resolve_db_path() -> Path:
    if LOCAL_DB.exists():
        return LOCAL_DB
    if SIBLING_DB.exists():
        return SIBLING_DB
    raise FileNotFoundError(
        f"Olist SQLite DB not found at {LOCAL_DB} or {SIBLING_DB}. Build ecommerce-delivery-analysis first."
    )
