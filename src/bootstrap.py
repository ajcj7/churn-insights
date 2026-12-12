"""Build whatever is missing: data -> database -> model. Safe to call every launch.

The Streamlit app calls ensure_artifacts() on first start, so a fresh
deployment on Streamlit Community Cloud needs no manual steps.

Run:  python -m src.bootstrap            (or --force to rebuild everything)
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DB_PATH, DEFAULT_N_CUSTOMERS, META_PATH, METRICS_PATH, MODEL_PATH, RAW_DIR
from src.make_sample_data import generate_and_save
from src.pipeline import REQUIRED_TABLES, run_pipeline
from src.train_model import train


def _tables(db_path: Path) -> set[str]:
    if not Path(db_path).exists():
        return set()
    try:
        con = sqlite3.connect(str(db_path))
        try:
            return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        finally:
            con.close()
    except sqlite3.Error:
        return set()


def ensure_artifacts(raw_dir: Path = RAW_DIR, db_path: Path = DB_PATH, model_path: Path = MODEL_PATH,
                     metrics_path: Path = METRICS_PATH, meta_path: Path = META_PATH, force: bool = False,
                     n_customers: int = DEFAULT_N_CUSTOMERS, log=print) -> dict:
    raw_dir, db_path = Path(raw_dir), Path(db_path)
    raw_dir.mkdir(parents=True, exist_ok=True)
    steps = []
    if not any(raw_dir.glob("*.csv")):
        log("[bootstrap] no CSV in data/raw -> generating synthetic demo data")
        generate_and_save(raw_dir, n_customers=n_customers)
        steps.append("generated synthetic data")

    tables = _tables(db_path)
    need_pipeline = force or not REQUIRED_TABLES <= tables or not Path(meta_path).exists()
    if need_pipeline:
        log("[bootstrap] building database")
        run_pipeline(raw_dir, db_path, meta_path, log=log)
        steps.append("built database")

    need_model = (need_pipeline or not Path(model_path).exists() or not Path(metrics_path).exists()
                  or "churn_scores" not in _tables(db_path))
    if need_model:
        log("[bootstrap] training model")
        train(db_path, model_path, metrics_path, log=log)
        steps.append("trained model")

    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    meta["bootstrap_steps"] = steps
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data, database and model if missing")
    parser.add_argument("--force", action="store_true", help="rebuild database and model")
    args = parser.parse_args()
    meta = ensure_artifacts(force=args.force)
    print(f"Ready. Steps run: {meta['bootstrap_steps'] or 'none (everything already built)'}")


if __name__ == "__main__":
    main()
