"""Load the named queries in sql/kpis.sql (blocks start with '-- name: <id>')."""
from __future__ import annotations

import re
from pathlib import Path

from src.config import SQL_PATH

_NAME_RE = re.compile(r"^--\s*name:\s*([A-Za-z0-9_]+)\s*$")


def load_kpi_queries(path: Path = SQL_PATH) -> dict[str, dict[str, str]]:
    """Return {name: {"sql": ..., "insight": ...}} in file order."""
    queries: dict[str, dict[str, str]] = {}
    name, lines = None, []

    def flush():
        if name is None:
            return
        insight_lines = []
        for line in lines:
            if not line.strip().startswith("--"):
                break
            text = line.strip()[2:].strip()
            text = re.sub(r"^insight:\s*", "", text)
            if text:
                insight_lines.append(text)
        queries[name] = {"sql": "\n".join(lines).strip(), "insight": " ".join(insight_lines)}

    for line in Path(path).read_text(encoding="utf-8").splitlines():
        match = _NAME_RE.match(line.strip())
        if match:
            flush()
            name, lines = match.group(1), []
        elif name is not None:
            lines.append(line)
    flush()
    return queries
