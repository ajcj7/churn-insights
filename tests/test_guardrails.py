"""SQL guardrails: only one read-only SELECT/WITH may ever run."""
import sqlite3

import pytest

from src.sql_guard import SQLGuardError, connect_readonly, run_readonly_query, validate_sql

ALLOWED = [
    "SELECT 1",
    "select * from orders",
    "SELECT * FROM orders;",
    "  WITH x AS (SELECT 1 AS a) SELECT a FROM x  ",
    "-- drop table orders (only a comment)\nSELECT 1",
    "SELECT 'please delete me' AS just_text",
    "/* update */ SELECT city FROM customers",
]

BLOCKED = [
    "",
    "   ",
    "DELETE FROM orders",
    "drop table orders",
    "INSERT INTO orders (order_id) VALUES ('x')",
    "UPDATE orders SET amount = 0",
    "SELECT 1; DROP TABLE orders",
    "SELECT 1; SELECT 2",
    "PRAGMA table_info(orders)",
    "ATTACH DATABASE 'x.db' AS x",
    "WITH x AS (SELECT 1) DELETE FROM orders",
    "CREATE TABLE t (a int)",
    "/* sneaky */ DeLeTe FROM orders",
    "SELECT load_extension('evil')",
    "VACUUM",
    "SELECT 'unterminated",
]


@pytest.mark.parametrize("sql", ALLOWED)
def test_allowed_queries_pass(sql):
    assert validate_sql(sql)


@pytest.mark.parametrize("sql", BLOCKED)
def test_blocked_queries_raise(sql):
    with pytest.raises(SQLGuardError):
        validate_sql(sql)


def test_run_blocked_query_never_touches_db(project):
    before = run_readonly_query(project["db"], "SELECT COUNT(*) AS n FROM orders")["n"].iloc[0]
    with pytest.raises(SQLGuardError):
        run_readonly_query(project["db"], "DELETE FROM orders")
    after = run_readonly_query(project["db"], "SELECT COUNT(*) AS n FROM orders")["n"].iloc[0]
    assert before == after > 0


def test_connection_is_read_only_even_without_validator(project):
    con = connect_readonly(project["db"])
    try:
        with pytest.raises(sqlite3.Error):
            con.execute("DELETE FROM orders")
        with pytest.raises(sqlite3.Error):
            con.execute("CREATE TABLE hacked (a INTEGER)")
    finally:
        con.close()


def test_parameters_are_bound_not_injected(project):
    evil = "Mumbai'; DROP TABLE orders; --"
    df = run_readonly_query(project["db"], "SELECT COUNT(*) AS n FROM orders WHERE city = :city", {"city": evil})
    assert df["n"].iloc[0] == 0
    assert run_readonly_query(project["db"], "SELECT COUNT(*) AS n FROM orders")["n"].iloc[0] > 0


def test_bad_parameters_rejected(project):
    with pytest.raises(SQLGuardError):
        run_readonly_query(project["db"], "SELECT :x AS x", {"x": ["list", "not", "allowed"]})
    with pytest.raises(SQLGuardError):
        run_readonly_query(project["db"], "SELECT 1", ["positional"])


def test_window_functions_and_ctes_work_read_only(project):
    df = run_readonly_query(
        project["db"],
        "WITH m AS (SELECT order_month, SUM(amount) AS r FROM orders GROUP BY order_month) "
        "SELECT order_month, r, RANK() OVER (ORDER BY r DESC) AS rk FROM m")
    assert len(df) > 0 and set(df.columns) == {"order_month", "r", "rk"}


def test_row_cap(project):
    df = run_readonly_query(project["db"], "SELECT * FROM orders", max_rows=7)
    assert len(df) == 7
