"""Data pipeline: load -> clean -> SQLite -> RFM features -> churn label.

Steps
  1. load_raw()      read CSVs from data/raw/ (our synthetic files, a generic
                     orders CSV, or the public Olist dataset)
  2. clean_orders()  dedupe, fix text, parse dates, impute nulls, cap outliers
  3. clean_customers()
  4. build_features() RFM + behaviour features as of a CUTOFF date, using only
                     orders on/before the cutoff. The churn label looks only at
                     the 90 days AFTER the cutoff. Features never see the label
                     window, so there is no data leakage.
  5. write everything to SQLite (data/analytics.db)

Run:  python -m src.pipeline
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CHURN_WINDOW_DAYS, DB_PATH, META_PATH, RAW_DIR

ORDER_ALIASES = {
    "order_id": ["order_id", "orderid", "invoice", "invoiceno", "invoice_no", "order_number", "transaction_id"],
    "customer_id": ["customer_id", "customerid", "customer_unique_id", "client_id", "user_id", "customer"],
    "order_date": ["order_date", "orderdate", "invoicedate", "invoice_date", "order_purchase_timestamp",
                   "order_datetime", "purchase_date", "date", "timestamp"],
    "category": ["category", "product_category", "product_category_name_english", "product_category_name",
                 "category_name", "department"],
    "quantity": ["quantity", "qty", "units", "quantity_ordered"],
    "unit_price": ["unit_price", "unitprice", "price", "item_price"],
    "discount_pct": ["discount_pct", "discount", "discount_percent", "discount_rate"],
    "amount": ["amount", "revenue", "sales", "order_amount", "total", "total_amount", "payment_value",
               "order_value"],
    "delivery_days": ["delivery_days", "days_to_deliver", "shipping_days"],
    "review_score": ["review_score", "rating", "review", "stars"],
    "payment_method": ["payment_method", "payment_type", "payment"],
    "city": ["city", "customer_city", "town", "region", "state", "country"],
}
CUSTOMER_ALIASES = {
    "customer_id": ORDER_ALIASES["customer_id"],
    "signup_date": ["signup_date", "registration_date", "created_at", "join_date", "signup"],
    "city": ORDER_ALIASES["city"],
    "acquisition_channel": ["acquisition_channel", "channel", "source", "utm_source", "marketing_channel"],
}
REQUIRED_TABLES = {"orders", "customers", "customer_features", "current_features"}


# --------------------------------------------------------------------------- loading
def _standardize(df: pd.DataFrame, aliases: dict[str, list[str]]) -> pd.DataFrame:
    """Lower-case column names and rename known aliases to our schema."""
    df = df.copy()
    df.columns = [re.sub(r"[^a-z0-9_]", "", str(c).strip().lower().replace(" ", "_")) for c in df.columns]
    rename, used = {}, set()
    for target, options in aliases.items():
        if target in df.columns:
            used.add(target)
            continue
        for opt in options:
            if opt in df.columns and opt not in used and opt not in aliases:
                rename[opt] = target
                used.add(opt)
                break
    return df.rename(columns=rename)


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False, encoding_errors="replace")


def _load_olist(raw: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert the public Olist Brazilian e-commerce files to our schema."""
    def read(name: str, required: bool = True):
        p = raw / name
        if not p.exists():
            if required:
                raise FileNotFoundError(f"Olist file missing from data/raw/: {name}")
            return None
        return _read_csv(p)

    orders = read("olist_orders_dataset.csv")
    custs = read("olist_customers_dataset.csv")
    items = read("olist_order_items_dataset.csv")
    products = read("olist_products_dataset.csv", False)
    translation = read("product_category_name_translation.csv", False)
    reviews = read("olist_order_reviews_dataset.csv", False)
    payments = read("olist_order_payments_dataset.csv", False)

    if "order_status" in orders.columns:
        orders = orders[~orders["order_status"].isin(["canceled", "unavailable"])]
    if products is not None:
        cat = products[["product_id", "product_category_name"]].copy()
        cat["category"] = cat["product_category_name"]
        if translation is not None:
            cat = cat.merge(translation, on="product_category_name", how="left")
            cat["category"] = cat["product_category_name_english"].fillna(cat["product_category_name"])
        items = items.merge(cat[["product_id", "category"]], on="product_id", how="left")
    else:
        items["category"] = np.nan
    item_agg = items.groupby("order_id").agg(
        quantity=("order_item_id", "count"), amount=("price", "sum"), category=("category", "first"))
    o = orders.merge(item_agg, left_on="order_id", right_index=True, how="inner")
    o = o.merge(custs[["customer_id", "customer_unique_id", "customer_city"]], on="customer_id", how="left")
    purchase = pd.to_datetime(o["order_purchase_timestamp"], errors="coerce")
    if "order_delivered_customer_date" in o.columns:
        delivered = pd.to_datetime(o["order_delivered_customer_date"], errors="coerce")
        delivery_days = (delivered - purchase).dt.days.astype(float).values
    else:
        delivery_days = np.full(len(o), np.nan)
    out = pd.DataFrame({
        "order_id": o["order_id"].values,
        "customer_id": o["customer_unique_id"].fillna(o["customer_id"]).values,
        "order_date": purchase.values,
        "category": o["category"].values,
        "quantity": o["quantity"].values,
        "unit_price": (o["amount"] / o["quantity"]).values,
        "discount_pct": 0.0,
        "delivery_days": delivery_days,
        "city": o["customer_city"].values,
    })
    if reviews is not None:
        out["review_score"] = out["order_id"].map(reviews.groupby("order_id")["review_score"].mean())
    if payments is not None:
        out["payment_method"] = out["order_id"].map(payments.groupby("order_id")["payment_type"].first())
    customers = out.groupby("customer_id").agg(city=("city", "first")).reset_index()
    customers["acquisition_channel"] = "Unknown"
    return customers, out


def load_raw(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Return (customers, orders, source_name) from data/raw/."""
    raw_dir = Path(raw_dir)
    if (raw_dir / "olist_orders_dataset.csv").exists():
        customers, orders = _load_olist(raw_dir)
        return customers, orders, "Olist (real e-commerce data)"
    orders_path = raw_dir / "orders.csv"
    if not orders_path.exists():
        csvs = sorted(p for p in raw_dir.glob("*.csv") if p.name != "customers.csv")
        if len(csvs) != 1:
            raise FileNotFoundError(
                f"Put orders.csv (and optionally customers.csv) in {raw_dir}, or the Olist CSV files. "
                f"Found: {[p.name for p in csvs] or 'no CSV files'}")
        orders_path = csvs[0]
    orders = _standardize(_read_csv(orders_path), ORDER_ALIASES)
    cust_path = raw_dir / "customers.csv"
    customers = (_standardize(_read_csv(cust_path), CUSTOMER_ALIASES) if cust_path.exists()
                 else pd.DataFrame(columns=["customer_id"]))
    source = "Synthetic demo data" if (raw_dir / "SYNTHETIC_DATA.txt").exists() else f"Your CSV ({orders_path.name})"
    return customers, orders, source


# --------------------------------------------------------------------------- cleaning
def _clean_id(s: pd.Series) -> pd.Series:
    missing = s.isna()
    out = s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    out = out.where(~missing & (out != "") & (out.str.lower() != "nan"), np.nan)
    return out


def _clean_text(s: pd.Series, title: bool = True) -> pd.Series:
    def fix(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return np.nan
        text = " ".join(str(v).replace("_", " ").split())
        if text == "" or text.lower() in {"nan", "none", "null"}:
            return np.nan
        return text.title() if title else text
    return s.map(fix).astype(object)


def _parse_dates(s: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(s, errors="coerce")
    if parsed.isna().mean() > 0.5:  # mixed formats in a real file: try harder
        try:
            parsed = pd.to_datetime(s, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            pass
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    return parsed


def _upper_fence(s: pd.Series, k: float = 3.0):
    s = s.dropna()
    if len(s) < 4:
        return None
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if not np.isfinite(iqr) or iqr <= 0:
        return None
    return float(q3 + k * iqr)


def clean_orders(orders: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean the orders table and return (clean_df, report)."""
    df = orders.copy()
    report: dict = {"raw_order_rows": int(len(df))}
    if "customer_id" not in df.columns or "order_date" not in df.columns:
        raise ValueError("Orders data needs at least a customer id column and an order date column.")
    if "amount" not in df.columns and "unit_price" not in df.columns:
        raise ValueError("Orders data needs an amount/revenue column or a unit price column.")
    defaults = {"order_id": np.nan, "category": np.nan, "quantity": 1, "discount_pct": 0.0,
                "delivery_days": np.nan, "review_score": np.nan, "payment_method": np.nan,
                "city": np.nan, "unit_price": np.nan, "amount": np.nan}
    for col, value in defaults.items():
        if col not in df.columns:
            df[col] = value

    # 1) consistent text + types
    df["customer_id"] = _clean_id(df["customer_id"])
    df["order_id"] = _clean_id(df["order_id"])
    df["category"] = _clean_text(df["category"])
    df["city"] = _clean_text(df["city"])
    df["payment_method"] = _clean_text(df["payment_method"], title=False)
    df["order_date"] = _parse_dates(df["order_date"]).dt.normalize()
    for col in ["quantity", "unit_price", "discount_pct", "amount", "delivery_days", "review_score"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    # 2) rows we cannot use
    before = len(df)
    df = df.dropna(subset=["customer_id", "order_date"])
    report["dropped_missing_customer_or_date"] = int(before - len(df))

    # 3) exact duplicates (e.g. records loaded twice)
    before = len(df)
    df = df.drop_duplicates()
    report["exact_duplicates_removed"] = int(before - len(df))

    # 4) returns / zero quantities are not purchases
    df["quantity"] = df["quantity"].fillna(1)
    before = len(df)
    df = df[df["quantity"] > 0].copy()
    report["returns_or_zero_qty_removed"] = int(before - len(df))

    # 5) impute missing values
    imputed = {}
    max_discount = df["discount_pct"].max()
    if pd.notna(max_discount) and 0 < max_discount <= 1:
        df["discount_pct"] = df["discount_pct"] * 100  # fractions (0.1) -> percent (10)
    imputed["discount_pct"] = int(df["discount_pct"].isna().sum())
    df["discount_pct"] = df["discount_pct"].fillna(0.0).clip(0, 100)

    df.loc[df["unit_price"] <= 0, "unit_price"] = np.nan
    derive = df["unit_price"].isna() & df["amount"].notna() & (df["amount"] > 0)
    df.loc[derive, "unit_price"] = df.loc[derive, "amount"] / (
        df.loc[derive, "quantity"] * (1 - df.loc[derive, "discount_pct"].clip(upper=99) / 100))
    imputed["category"] = int(df["category"].isna().sum())
    known = df.dropna(subset=["category"])
    if len(known):  # a customer's missing category -> the category they buy most often
        usual = (known.groupby(["customer_id", "category"]).size().reset_index(name="n")
                 .sort_values(["customer_id", "n"], ascending=[True, False])
                 .drop_duplicates("customer_id").set_index("customer_id")["category"])
        df["category"] = df["category"].fillna(df["customer_id"].map(usual))
    df["category"] = df["category"].fillna("Unknown")
    imputed["unit_price"] = int(df["unit_price"].isna().sum())
    df["unit_price"] = df["unit_price"].fillna(df.groupby("category")["unit_price"].transform("median"))
    df["unit_price"] = df["unit_price"].fillna(df["unit_price"].median())
    for col in ["delivery_days", "review_score"]:
        imputed[col] = int(df[col].isna().sum())
        if df[col].notna().any():  # a column that is entirely missing stays missing
            df[col] = df[col].fillna(df[col].median())
    imputed["payment_method"] = int(df["payment_method"].isna().sum())
    df["payment_method"] = df["payment_method"].fillna("Unknown")
    report["nulls_imputed"] = imputed

    # 6) cap outliers with an IQR fence (Q3 + 3*IQR); prices per category
    capped = {}
    fence = _upper_fence(df["quantity"])
    if fence is not None:
        capped["quantity"] = int((df["quantity"] > fence).sum())
        df["quantity"] = df["quantity"].clip(upper=np.floor(fence))
    global_price_fence = _upper_fence(df["unit_price"])
    caps = df.groupby("category")["unit_price"].transform(
        lambda s: _upper_fence(s) if len(s) >= 20 and _upper_fence(s) is not None else np.nan)
    caps = caps.astype(float).fillna(global_price_fence if global_price_fence is not None else np.inf)
    over = df["unit_price"] > caps
    capped["unit_price"] = int(over.sum())
    df.loc[over, "unit_price"] = caps[over]
    fence = _upper_fence(df["delivery_days"])
    if fence is not None:
        capped["delivery_days"] = int((df["delivery_days"] > fence).sum())
        df["delivery_days"] = df["delivery_days"].clip(upper=fence)
    report["outliers_capped"] = capped

    # 7) revenue = quantity x price x (1 - discount)
    df["unit_price"] = df["unit_price"].round(2)
    df["amount"] = (df["quantity"] * df["unit_price"] * (1 - df["discount_pct"] / 100)).round(2)

    # 8) one row per order (line-item files such as Online Retail get collapsed)
    missing_id = df["order_id"].isna()
    df.loc[missing_id, "order_id"] = [f"AUTO{i:08d}" for i in range(int(missing_id.sum()))]
    if df["order_id"].duplicated().any():
        before = len(df)
        df = df.groupby("order_id", sort=False).agg(
            customer_id=("customer_id", "first"), order_date=("order_date", "min"),
            category=("category", "first"), quantity=("quantity", "sum"), amount=("amount", "sum"),
            discount_pct=("discount_pct", "mean"), delivery_days=("delivery_days", "mean"),
            review_score=("review_score", "mean"), payment_method=("payment_method", "first"),
            city=("city", "first")).reset_index()
        df["unit_price"] = (df["amount"] / df["quantity"]).round(2)
        report["line_items_merged_into_orders"] = int(before - len(df))

    df = df.sort_values("order_date").reset_index(drop=True)
    report["clean_order_rows"] = int(len(df))
    return df, report


def clean_customers(customers: pd.DataFrame, orders: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = customers.copy()
    for col in ["customer_id", "signup_date", "city", "acquisition_channel"]:
        if col not in df.columns:
            df[col] = np.nan
    report = {"raw_customer_rows": int(len(df))}
    df["customer_id"] = _clean_id(df["customer_id"])
    df["city"] = _clean_text(df["city"])
    df["acquisition_channel"] = _clean_text(df["acquisition_channel"], title=False)
    df = df.dropna(subset=["customer_id"])
    before = len(df)
    df = df.sort_values("city", na_position="last").drop_duplicates("customer_id", keep="first")
    report["duplicate_customers_removed"] = int(before - len(df))

    # customers that appear only in orders
    known = set(df["customer_id"])
    extra = pd.DataFrame({"customer_id": sorted(set(orders["customer_id"]) - known)})
    report["customers_added_from_orders"] = int(len(extra))
    df = pd.concat([df, extra], ignore_index=True)

    order_city = orders.dropna(subset=["city"]).groupby("customer_id")["city"].first()
    report["missing_city_filled"] = int(df["city"].isna().sum())
    df["city"] = df["city"].fillna(df["customer_id"].map(order_city)).fillna("Unknown")
    df["acquisition_channel"] = df["acquisition_channel"].fillna("Unknown")
    first_order = orders.groupby("customer_id")["order_date"].min()
    signup = _parse_dates(df["signup_date"])
    df["signup_date"] = signup.fillna(df["customer_id"].map(first_order))
    df = df[["customer_id", "signup_date", "city", "acquisition_channel"]].reset_index(drop=True)
    report["clean_customer_rows"] = int(len(df))
    return df, report


# --------------------------------------------------------------------------- features
def _score(values: pd.Series) -> pd.Series:
    """1-5 score by percentile rank (works for any number of customers)."""
    return np.ceil(values.rank(method="first", pct=True) * 5).clip(1, 5).astype(int)


def _segment(r: pd.Series, f: pd.Series) -> np.ndarray:
    conditions = [(r >= 4) & (f >= 4), (r <= 2) & (f >= 3), f >= 3, r >= 4, r <= 2]
    choices = ["Champions", "At Risk", "Loyal", "New & Promising", "Hibernating"]
    return np.select(conditions, choices, default="Needs Attention")


def build_features(orders: pd.DataFrame, customers: pd.DataFrame, as_of,
                   window_days: int = CHURN_WINDOW_DAYS, with_label: bool = True) -> pd.DataFrame:
    """Customer features using ONLY orders on/before `as_of`.

    If with_label is True, add `churned` = 1 when the customer made no order in
    (as_of, as_of + window_days]. The label window is never used for features.
    """
    as_of = pd.Timestamp(as_of)
    hist = orders[orders["order_date"] <= as_of]
    if hist.empty:
        raise ValueError("No orders on or before the cutoff date.")
    g = hist.groupby("customer_id")
    feats = pd.DataFrame({
        "first_order": g["order_date"].min(),
        "last_order": g["order_date"].max(),
        "frequency": g["order_id"].nunique(),
        "monetary": g["amount"].sum(),
        "avg_discount_pct": g["discount_pct"].mean(),
        "avg_review_score": g["review_score"].mean(),
        "avg_delivery_days": g["delivery_days"].mean(),
        "n_categories": g["category"].nunique(),
    })
    feats["discount_share"] = (hist["discount_pct"] > 0).groupby(hist["customer_id"]).mean()
    recent = hist[hist["order_date"] > as_of - pd.Timedelta(days=window_days)]
    feats["orders_last_90d"] = recent.groupby("customer_id").size().reindex(feats.index).fillna(0).astype(int)
    feats["recency_days"] = (as_of - feats["last_order"]).dt.days
    feats["tenure_days"] = (as_of - feats["first_order"]).dt.days
    feats["avg_order_value"] = feats["monetary"] / feats["frequency"]
    top_cat = (hist.groupby(["customer_id", "category"])["amount"].sum().reset_index()
               .sort_values(["customer_id", "amount"], ascending=[True, False])
               .drop_duplicates("customer_id").set_index("customer_id")["category"])
    feats["top_category"] = top_cat
    feats.index.name = "customer_id"
    feats = feats.reset_index()

    cust = customers[["customer_id", "city", "acquisition_channel"]].drop_duplicates("customer_id")
    feats = feats.merge(cust, on="customer_id", how="left")
    feats["city"] = feats["city"].fillna("Unknown")
    feats["acquisition_channel"] = feats["acquisition_channel"].fillna("Unknown")

    feats["r_score"] = _score(-feats["recency_days"])
    feats["f_score"] = _score(feats["frequency"])
    feats["m_score"] = _score(feats["monetary"])
    feats["rfm_score"] = feats["r_score"] * 100 + feats["f_score"] * 10 + feats["m_score"]
    feats["segment"] = _segment(feats["r_score"], feats["f_score"])

    if with_label:
        future = orders[(orders["order_date"] > as_of)
                        & (orders["order_date"] <= as_of + pd.Timedelta(days=window_days))]
        feats["churned"] = (~feats["customer_id"].isin(set(future["customer_id"]))).astype(int)
    feats["as_of_date"] = as_of.strftime("%Y-%m-%d")
    feats["first_order"] = feats["first_order"].dt.strftime("%Y-%m-%d")
    feats["last_order"] = feats["last_order"].dt.strftime("%Y-%m-%d")
    for col in ["monetary", "avg_order_value", "avg_discount_pct", "avg_review_score",
                "avg_delivery_days", "discount_share"]:
        feats[col] = feats[col].astype(float).round(4)
    return feats


# --------------------------------------------------------------------------- database
INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id);
CREATE INDEX IF NOT EXISTS idx_orders_month ON orders(order_month);
CREATE INDEX IF NOT EXISTS idx_orders_city ON orders(city);
CREATE INDEX IF NOT EXISTS idx_orders_category ON orders(category);
CREATE INDEX IF NOT EXISTS idx_features_customer ON customer_features(customer_id);
"""


def write_tables(db_path: Path, tables: dict[str, pd.DataFrame]) -> None:
    """Build the DB in a temp file, then swap it in (readers never see half a DB)."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_name(db_path.name + ".building")
    if tmp.exists():
        tmp.unlink()
    con = sqlite3.connect(str(tmp))
    try:
        for name, frame in tables.items():
            frame.to_sql(name, con, index=False, if_exists="replace")
        con.executescript(INDEX_SQL)
        con.commit()
    finally:
        con.close()
    os.replace(tmp, db_path)


def run_pipeline(raw_dir: Path = RAW_DIR, db_path: Path = DB_PATH, meta_path: Path = META_PATH,
                 window_days: int = CHURN_WINDOW_DAYS, log=print) -> dict:
    customers_raw, orders_raw, source = load_raw(raw_dir)
    orders, order_report = clean_orders(orders_raw)
    customers, customer_report = clean_customers(customers_raw, orders)
    orders["city"] = orders["customer_id"].map(customers.set_index("customer_id")["city"]).fillna("Unknown")

    min_date, max_date = orders["order_date"].min(), orders["order_date"].max()
    if (max_date - min_date).days < window_days + 30:
        raise ValueError(f"Need at least {window_days + 30} days of order history to measure churn; "
                         f"got {(max_date - min_date).days} days.")
    cutoff = max_date - pd.Timedelta(days=window_days)
    train_features = build_features(orders, customers, cutoff, window_days, with_label=True)
    current_features = build_features(orders, customers, max_date, window_days, with_label=False)

    db_orders = orders[["order_id", "customer_id", "order_date", "city", "category", "quantity",
                        "unit_price", "discount_pct", "amount", "delivery_days", "review_score",
                        "payment_method"]].copy()
    db_orders.insert(3, "order_month", db_orders["order_date"].dt.strftime("%Y-%m"))
    db_orders["order_date"] = db_orders["order_date"].dt.strftime("%Y-%m-%d")
    db_customers = customers.copy()
    db_customers["signup_date"] = pd.to_datetime(db_customers["signup_date"]).dt.strftime("%Y-%m-%d")

    write_tables(db_path, {
        "orders": db_orders,
        "customers": db_customers,
        "customer_features": train_features,
        "current_features": current_features,
    })

    meta = {
        "source": source,
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "data_start": min_date.strftime("%Y-%m-%d"),
        "data_end": max_date.strftime("%Y-%m-%d"),
        "cutoff_date": cutoff.strftime("%Y-%m-%d"),
        "churn_window_days": window_days,
        "n_orders": int(len(orders)),
        "n_customers": int(len(customers)),
        "n_customers_modelled": int(len(train_features)),
        "churn_rate": round(float(train_features["churned"].mean()), 4),
        "cleaning": {"orders": order_report, "customers": customer_report},
    }
    meta_path = Path(meta_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"[pipeline] source: {source}")
    log(f"[pipeline] {order_report['raw_order_rows']:,} raw order rows -> {len(orders):,} clean orders "
        f"({order_report['exact_duplicates_removed']} duplicates removed)")
    log(f"[pipeline] cutoff {meta['cutoff_date']}: {len(train_features):,} customers, "
        f"churn rate {meta['churn_rate']:.1%}")
    log(f"[pipeline] database written to {db_path}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean raw data, build SQLite DB and churn features")
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    args = parser.parse_args()
    run_pipeline(args.raw, args.db)


if __name__ == "__main__":
    main()
