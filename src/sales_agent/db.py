"""Strict read-only SQLite connector with SQL validation guardrails."""

from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from sales_agent.config import MAX_RESULT_ROWS, resolve_db_path

FORBIDDEN_SQL_PATTERNS = [
    r"\bINSERT\b",
    r"\bUPDATE\b",
    r"\bDELETE\b",
    r"\bDROP\b",
    r"\bALTER\b",
    r"\bCREATE\b",
    r"\bREPLACE\b",
    r"\bTRUNCATE\b",
    r"\bATTACH\b",
    r"\bDETACH\b",
    r"\bVACUUM\b",
    r"\bREINDEX\b",
    r"\bGRANT\b",
    r"\bREVOKE\b",
    r"\bPRAGMA\b",
    r"\bBEGIN\b",
    r"\bCOMMIT\b",
    r"\bROLLBACK\b",
]
_FORBIDDEN_RE = re.compile("|".join(FORBIDDEN_SQL_PATTERNS), re.IGNORECASE)


class ReadOnlyViolationError(ValueError):
    """Raised when a query violates the read-only SQL policy."""


def validate_readonly_sql(sql: str) -> str:
    """Validate that SQL is a single read-only SELECT/WITH statement."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise ReadOnlyViolationError("Empty SQL query.")
    # Disallow SQL comments that could hide statements and multi-statement semicolons
    no_strings = re.sub(r"'[^']*'", "''", cleaned)
    if ";" in no_strings:
        raise ReadOnlyViolationError("Multiple SQL statements are forbidden.")
    if re.search(r"--|/\*", no_strings):
        raise ReadOnlyViolationError("SQL comments are disallowed for safety.")
    if not re.match(r"^(SELECT|WITH)\b", no_strings, re.IGNORECASE):
        raise ReadOnlyViolationError("Only SELECT and WITH (CTE) queries are allowed.")
    match = _FORBIDDEN_RE.search(no_strings)
    if match:
        raise ReadOnlyViolationError(f"Forbidden SQL keyword detected: {match.group(0).upper()}")
    return cleaned


class ReadOnlyDatabase:
    """Read-only SQLite wrapper enforcing URI mode=ro, query_only, and row caps."""

    def __init__(self, db_path: Path | None = None, max_rows: int = MAX_RESULT_ROWS) -> None:
        self.db_path = Path(db_path) if db_path else resolve_db_path()
        self.max_rows = max_rows

    def _connect(self) -> sqlite3.Connection:
        uri = f"file:{self.db_path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.execute("PRAGMA query_only = ON;")
        conn.row_factory = sqlite3.Row
        return conn

    def list_tables(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            return [r["name"] for r in rows]

    def describe_table(self, table_name: str) -> dict[str, Any]:
        tables = self.list_tables()
        if table_name not in tables:
            raise ValueError(f"Unknown table '{table_name}'. Available: {tables}")
        with self._connect() as conn:
            cols = [
                {"name": r["name"], "type": r["type"], "pk": bool(r["pk"])}
                for r in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
            ]
            row_count = int(conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0])
            sample = [dict(r) for r in conn.execute(f"SELECT * FROM {table_name} LIMIT 2").fetchall()]
            return {"table": table_name, "row_count": row_count, "columns": cols, "sample_rows": sample}

    def execute_query(self, sql: str) -> dict[str, Any]:
        safe_sql = validate_readonly_sql(sql)
        t0 = time.perf_counter()
        with self._connect() as conn:
            cursor = conn.execute(safe_sql)
            cols = [d[0] for d in cursor.description] if cursor.description else []
            rows = cursor.fetchmany(self.max_rows + 1)
            truncated = len(rows) > self.max_rows
            if truncated:
                rows = rows[: self.max_rows]
            data = [dict(zip(cols, row)) for row in rows]
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "sql": safe_sql,
            "columns": cols,
            "rows": data,
            "row_count": len(data),
            "truncated": truncated,
            "latency_ms": elapsed_ms,
        }
