"""Model Context Protocol (MCP) server exposing read-only SQL, metric, and calculator tools."""

from __future__ import annotations

import sqlite3
from typing import Any

from mcp.server.fastmcp import FastMCP

from sales_agent.calculator import safe_calculate
from sales_agent.db import ReadOnlyDatabase, ReadOnlyViolationError
from sales_agent.semantic_layer import lookup_metric as _lookup_metric

mcp = FastMCP("olist-sales-analytics")
_db = ReadOnlyDatabase()


@mcp.tool()
def list_tables() -> list[str]:
    """List all tables available in the read-only Olist SQLite database."""
    return _db.list_tables()


@mcp.tool()
def describe_table(table_name: str) -> dict[str, Any]:
    """Return column schema, row count, and 2 sample rows for a table."""
    return _db.describe_table(table_name)


@mcp.tool()
def lookup_metric(metric_name: str) -> dict[str, Any]:
    """Look up canonical business metric definitions, SQL formulas, and join caveats."""
    return _lookup_metric(metric_name)


@mcp.tool()
def execute_readonly_sql(query: str) -> dict[str, Any]:
    """Execute a validated read-only SELECT/WITH SQL query (capped at 200 rows)."""
    try:
        return {"ok": True, **_db.execute_query(query)}
    except (ReadOnlyViolationError, sqlite3.Error, ValueError, OSError) as exc:
        return {"ok": False, "error": str(exc), "sql": query}


@mcp.tool()
def calculate(expression: str) -> dict[str, Any]:
    """Safely evaluate arithmetic expressions (ratios, percentage deltas, margins)."""
    try:
        return {"ok": True, "expression": expression, "result": safe_calculate(expression)}
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError) as exc:
        return {"ok": False, "expression": expression, "error": str(exc)}


if __name__ == "__main__":
    mcp.run()
