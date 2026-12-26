"""Security, read-only SQL policy, and calculator tests."""

import sqlite3
from pathlib import Path

import pytest

from sales_agent.calculator import safe_calculate
from sales_agent.db import ReadOnlyDatabase, ReadOnlyViolationError, validate_readonly_sql


@pytest.mark.parametrize("bad_sql", [
    "DROP TABLE orders",
    "DELETE FROM orders WHERE order_id = '1'",
    "INSERT INTO orders VALUES ('a','b','c',null,null,null,null,null)",
    "UPDATE orders SET order_status = 'x'",
    "SELECT 1; DROP TABLE orders",
    "PRAGMA writable_schema = ON",
    "SELECT * FROM orders -- sneaky comment",
    "ATTACH DATABASE '/tmp/x.db' AS x",
])
def test_readonly_validator_blocks_unsafe_sql(bad_sql):
    with pytest.raises(ReadOnlyViolationError):
        validate_readonly_sql(bad_sql)


def test_readonly_db_allows_select_and_blocks_write(tmp_path: Path):
    db_file = tmp_path / "mini.db"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE orders (order_id TEXT, order_status TEXT)")
    conn.execute("INSERT INTO orders VALUES ('1', 'delivered'), ('2', 'canceled')")
    conn.commit()
    conn.close()

    ro = ReadOnlyDatabase(db_file)
    assert ro.list_tables() == ["orders"]
    res = ro.execute_query("SELECT COUNT(*) AS cnt FROM orders WHERE order_status = 'delivered'")
    assert res["rows"] == [{"cnt": 1}]
    with pytest.raises(ReadOnlyViolationError):
        ro.execute_query("DELETE FROM orders")


def test_safe_calculator():
    assert safe_calculate("(25 + 15) / 100 * 100") == 40.0
    assert safe_calculate("15419773.75 / 96478") == pytest.approx(159.8268, rel=1e-3)
    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('echo hi')")
