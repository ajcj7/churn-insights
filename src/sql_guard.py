"""SQL guardrails: only ever run ONE read-only SELECT/WITH statement.

Three independent layers of protection (defence in depth):
  1. validate_sql()  - text check: a single statement that starts with SELECT or
                       WITH and contains no write/DDL/admin keywords (comments
                       and string literals are ignored while checking).
  2. read-only DB    - the file is opened with SQLite URI mode=ro and
                       PRAGMA query_only=ON, so writes fail even if 1 is fooled.
  3. authorizer      - SQLite itself is told to deny every action except
                       reading tables and calling functions.
User values (city, year, ...) are ALWAYS passed as bound parameters, never
pasted into the SQL text, so they cannot change the query (no SQL injection).
"""
from __future__ import annotations

import re
import sqlite3
import time
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

MAX_SQL_LENGTH = 20_000
DEFAULT_MAX_ROWS = 5_000
DEFAULT_TIMEOUT_S = 5.0

FORBIDDEN_KEYWORDS = (
    "insert", "update", "delete", "drop", "alter", "create", "replace", "attach", "detach",
    "pragma", "vacuum", "reindex", "truncate", "begin", "commit", "rollback", "savepoint",
    "release", "analyze", "grant", "revoke", "merge", "upsert", "load_extension",
    "readfile", "writefile", "fts3_tokenizer",
)
_FORBIDDEN_RE = re.compile(r"\b(" + "|".join(FORBIDDEN_KEYWORDS) + r")\b", re.IGNORECASE)

# SQLite authorizer action codes that a plain SELECT needs.
_SQLITE_READ = getattr(sqlite3, "SQLITE_READ", 20)
_SQLITE_SELECT = getattr(sqlite3, "SQLITE_SELECT", 21)
_SQLITE_FUNCTION = getattr(sqlite3, "SQLITE_FUNCTION", 31)
_SQLITE_RECURSIVE = getattr(sqlite3, "SQLITE_RECURSIVE", 33)
_ALLOWED_ACTIONS = {_SQLITE_READ, _SQLITE_SELECT, _SQLITE_FUNCTION, _SQLITE_RECURSIVE}


class SQLGuardError(ValueError):
    """Raised when a query is not allowed to run."""


def _skeleton(sql: str) -> str:
    """Return the SQL with comments removed and string literals emptied."""
    out, i, n = [], 0, len(sql)
    while i < n:
        ch = sql[i]
        if sql.startswith("--", i):
            j = sql.find("\n", i)
            i = n if j == -1 else j
            out.append(" ")
            continue
        if sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            if j == -1:
                raise SQLGuardError("Unterminated /* comment.")
            i = j + 2
            out.append(" ")
            continue
        if ch in ("'", '"', "`"):
            j = i + 1
            while True:
                j = sql.find(ch, j)
                if j == -1:
                    raise SQLGuardError("Unterminated quoted string.")
                if sql.startswith(ch * 2, j):  # escaped quote ('')
                    j += 2
                    continue
                break
            out.append("''" if ch == "'" else '"q"')
            i = j + 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def validate_sql(sql: str) -> str:
    """Raise SQLGuardError unless `sql` is a single read-only SELECT/WITH.

    Returns the SQL (with trailing semicolons removed) ready to execute.
    """
    if not isinstance(sql, str) or not sql.strip():
        raise SQLGuardError("Empty query.")
    if len(sql) > MAX_SQL_LENGTH:
        raise SQLGuardError("Query is too long.")
    skeleton = _skeleton(sql).strip()
    while skeleton.endswith(";"):
        skeleton = skeleton[:-1].rstrip()
    if not skeleton:
        raise SQLGuardError("Empty query.")
    if ";" in skeleton:
        raise SQLGuardError("Only a single statement is allowed.")
    first = re.match(r"\s*\(*\s*([A-Za-z]+)", skeleton)
    if not first or first.group(1).upper() not in ("SELECT", "WITH"):
        raise SQLGuardError("Only SELECT or WITH queries are allowed.")
    bad = _FORBIDDEN_RE.search(skeleton)
    if bad:
        raise SQLGuardError(f"Keyword not allowed in read-only queries: {bad.group(1).upper()}")
    cleaned = sql.strip()
    while cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()
    return cleaned


def _check_params(params) -> dict:
    if params is None:
        return {}
    if not isinstance(params, Mapping):
        raise SQLGuardError("Parameters must be a dict of named values.")
    clean = {}
    for key, value in params.items():
        if not isinstance(key, str) or not key.isidentifier():
            raise SQLGuardError(f"Bad parameter name: {key!r}")
        if value is not None and not isinstance(value, (str, int, float, bool)):
            raise SQLGuardError(f"Parameter {key} must be text or a number.")
        clean[key] = value
    return clean


def _authorizer(action, arg1, arg2, db_name, trigger):
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def connect_readonly(db_path) -> sqlite3.Connection:
    """Open the SQLite file read-only, with query_only and an allow-list authorizer."""
    path = Path(db_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Database not found: {path}")
    con = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5, check_same_thread=False)
    con.execute("PRAGMA query_only = ON")
    con.set_authorizer(_authorizer)
    return con


def run_readonly_query(db_path, sql: str, params=None, max_rows: int = DEFAULT_MAX_ROWS,
                       timeout_s: float = DEFAULT_TIMEOUT_S) -> pd.DataFrame:
    """Validate, then run `sql` read-only with bound `params`; return a DataFrame."""
    statement = validate_sql(sql)
    bound = _check_params(params)
    con = connect_readonly(db_path)
    try:
        deadline = time.monotonic() + timeout_s
        con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        cur = con.execute(statement, bound)
        columns = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchmany(max_rows)
    finally:
        con.close()
    return pd.DataFrame.from_records(rows, columns=columns)
