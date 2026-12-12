"""Central paths and settings so every module agrees on where things live."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DB_PATH = DATA_DIR / "analytics.db"
MODEL_PATH = DATA_DIR / "model.joblib"
METRICS_PATH = DATA_DIR / "metrics.json"
META_PATH = DATA_DIR / "pipeline_meta.json"
SQL_PATH = ROOT / "sql" / "kpis.sql"
EVAL_DIR = ROOT / "eval"

# A customer "churns" if they bought before the cutoff date but made
# no purchase in the CHURN_WINDOW_DAYS that follow it.
CHURN_WINDOW_DAYS = 90
RANDOM_STATE = 42
DEFAULT_N_CUSTOMERS = 2500

# Model features. Every one of them is computed ONLY from orders on or
# before the cutoff date, so the model never sees the future (no leakage).
FEATURES = [
    "recency_days",
    "frequency",
    "monetary",
    "avg_order_value",
    "tenure_days",
    "avg_discount_pct",
    "discount_share",
    "avg_review_score",
    "avg_delivery_days",
    "n_categories",
    "orders_last_90d",
]

FEATURE_LABELS = {
    "recency_days": "Days since last order",
    "frequency": "Number of orders",
    "monetary": "Total spend",
    "avg_order_value": "Average order value",
    "tenure_days": "Days since first order",
    "avg_discount_pct": "Average discount %",
    "discount_share": "Share of orders with a discount",
    "avg_review_score": "Average review score",
    "avg_delivery_days": "Average delivery days",
    "n_categories": "Distinct categories bought",
    "orders_last_90d": "Orders in last 90 days",
}
