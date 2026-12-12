"""Pipeline: cleaning, SQLite load, features, churn label, no leakage, real-CSV support."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src.kpis import load_kpi_queries
from src.make_sample_data import generate
from src.pipeline import (REQUIRED_TABLES, build_features, clean_customers, clean_orders, load_raw,
                          run_pipeline)
from src.sql_guard import run_readonly_query


def _read(db, sql):
    con = sqlite3.connect(str(db))
    try:
        return pd.read_sql_query(sql, con)
    finally:
        con.close()


def test_raw_data_is_messy():
    customers, orders = generate(n_customers=300, seed=1)
    assert orders.duplicated().sum() > 0
    assert orders["unit_price"].isna().sum() > 0
    assert (orders["quantity"] > 40).sum() > 0
    assert (orders["order_date"] == "not_a_date").sum() > 0
    assert customers["customer_id"].duplicated().sum() > 0


def test_cleaning_fixes_the_mess():
    _, orders = generate(n_customers=300, seed=2)
    clean, report = clean_orders(orders)
    assert report["exact_duplicates_removed"] > 0
    assert clean["order_id"].is_unique
    for col in ["customer_id", "order_date", "category", "unit_price", "amount", "discount_pct"]:
        assert clean[col].notna().all(), col
    assert (clean["quantity"] > 0).all()
    assert clean["quantity"].max() < 50          # outliers capped
    assert (clean["amount"] >= 0).all()
    assert set(clean["category"]) <= {"Electronics", "Fashion", "Home & Kitchen", "Beauty", "Sports",
                                      "Books", "Grocery", "Toys", "Unknown"}


def test_tables_exist(project):
    tables = set(_read(project["db"], "SELECT name FROM sqlite_master WHERE type='table'")["name"])
    assert REQUIRED_TABLES | {"churn_scores"} <= tables


def test_churn_rate_in_target_band(project):
    rate = project["meta_dict"]["churn_rate"]
    assert 0.20 <= rate <= 0.40, rate


def test_features_use_only_pre_cutoff_data(project):
    feats = _read(project["db"], "SELECT * FROM customer_features")
    orders = _read(project["db"], "SELECT * FROM orders")
    cutoff = feats["as_of_date"].iloc[0]
    assert (feats["recency_days"] >= 0).all()
    assert (feats["tenure_days"] >= feats["recency_days"]).all()
    assert (feats["last_order"] <= cutoff).all()
    pre_counts = orders[orders["order_date"] <= cutoff].groupby("customer_id")["order_id"].nunique()
    merged = feats.set_index("customer_id")["frequency"]
    assert (merged == pre_counts.reindex(merged.index)).all()
    pre_revenue = orders[orders["order_date"] <= cutoff].groupby("customer_id")["amount"].sum()
    assert np.allclose(feats.set_index("customer_id")["monetary"], pre_revenue.reindex(merged.index), atol=0.01)


def test_label_matches_post_cutoff_window(project):
    feats = _read(project["db"], "SELECT customer_id, churned, as_of_date FROM customer_features")
    orders = _read(project["db"], "SELECT customer_id, order_date FROM orders")
    cutoff = pd.Timestamp(feats["as_of_date"].iloc[0])
    dates = pd.to_datetime(orders["order_date"])
    window = orders[(dates > cutoff) & (dates <= cutoff + pd.Timedelta(days=90))]
    expected = (~feats["customer_id"].isin(set(window["customer_id"]))).astype(int)
    assert (feats["churned"].values == expected.values).all()


def test_build_features_ignores_future_orders():
    orders = pd.DataFrame({
        "order_id": ["a", "b", "c"], "customer_id": ["x", "x", "x"],
        "order_date": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-06-01"]),
        "amount": [10.0, 20.0, 1000.0], "discount_pct": [0.0, 10.0, 0.0],
        "review_score": [5.0, 4.0, 1.0], "delivery_days": [2.0, 3.0, 9.0], "category": ["A", "A", "B"]})
    customers = pd.DataFrame({"customer_id": ["x"], "city": ["Pune"], "acquisition_channel": ["Organic"]})
    f = build_features(orders, customers, "2024-03-01").iloc[0]
    assert f["frequency"] == 2 and f["monetary"] == 30.0 and f["n_categories"] == 1
    assert f["churned"] == 1  # next order is >90 days after the cutoff


def test_segments_and_rfm_scores(project):
    feats = _read(project["db"], "SELECT r_score, f_score, m_score, segment FROM current_features")
    for col in ["r_score", "f_score", "m_score"]:
        assert feats[col].between(1, 5).all()
    assert feats["segment"].nunique() >= 4


def test_all_kpi_queries_run(project):
    queries = load_kpi_queries()
    assert {"monthly_revenue", "category_ranking", "cohort_retention", "rfm_segments"} <= set(queries)
    for name, q in queries.items():
        assert q["insight"], f"{name} has no insight comment"
        df = run_readonly_query(project["db"], q["sql"])
        assert len(df.columns) > 0, name


def test_generic_csv_with_other_column_names(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rng = np.random.default_rng(0)
    n = 400
    pd.DataFrame({
        "InvoiceNo": [f"I{i}" for i in range(n)],
        "CustomerID": rng.integers(1000, 1060, n).astype(float),
        "InvoiceDate": pd.date_range("2023-01-01", periods=n, freq="D").strftime("%m/%d/%Y %H:%M"),
        "Quantity": rng.integers(1, 4, n),
        "UnitPrice": rng.uniform(5, 50, n).round(2),
        "Country": rng.choice(["United Kingdom", "France"], n),
    }).to_csv(raw / "online_retail.csv", index=False)
    meta = run_pipeline(raw, tmp_path / "x.db", tmp_path / "meta.json", log=lambda m: None)
    assert meta["n_orders"] == n
    orders = _read(tmp_path / "x.db", "SELECT * FROM orders")
    assert not orders["customer_id"].str.endswith(".0").any()


def test_olist_files_are_supported(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    n = 300
    rng = np.random.default_rng(1)
    purchase = pd.date_range("2017-01-01", periods=n, freq="D")
    cust_ids = [f"c{i}" for i in range(n)]
    unique_ids = [f"u{i % 80}" for i in range(n)]
    pd.DataFrame({"order_id": [f"o{i}" for i in range(n)], "customer_id": cust_ids,
                  "order_status": ["delivered"] * n,
                  "order_purchase_timestamp": purchase.strftime("%Y-%m-%d %H:%M:%S"),
                  "order_delivered_customer_date": (purchase + pd.Timedelta(days=5)).strftime("%Y-%m-%d %H:%M:%S")
                  }).to_csv(raw / "olist_orders_dataset.csv", index=False)
    pd.DataFrame({"customer_id": cust_ids, "customer_unique_id": unique_ids,
                  "customer_city": rng.choice(["sao paulo", "rio de janeiro"], n)}
                 ).to_csv(raw / "olist_customers_dataset.csv", index=False)
    pd.DataFrame({"order_id": [f"o{i}" for i in range(n)], "order_item_id": 1,
                  "product_id": rng.choice(["p1", "p2"], n), "price": rng.uniform(10, 200, n).round(2)}
                 ).to_csv(raw / "olist_order_items_dataset.csv", index=False)
    pd.DataFrame({"product_id": ["p1", "p2"], "product_category_name": ["beleza_saude", "esporte_lazer"]}
                 ).to_csv(raw / "olist_products_dataset.csv", index=False)
    pd.DataFrame({"product_category_name": ["beleza_saude", "esporte_lazer"],
                  "product_category_name_english": ["health_beauty", "sports_leisure"]}
                 ).to_csv(raw / "product_category_name_translation.csv", index=False)
    customers, orders, source = load_raw(raw)
    assert source.startswith("Olist")
    assert orders["customer_id"].nunique() == 80          # uses customer_unique_id
    clean, _ = clean_orders(orders)
    assert set(clean["category"]) == {"Health Beauty", "Sports Leisure"}
    assert (clean["delivery_days"] == 5).all()
    cust, _ = clean_customers(customers, clean)
    assert set(cust["city"]) <= {"Sao Paulo", "Rio De Janeiro"}


def test_missing_required_columns_gives_clear_error():
    with pytest.raises(ValueError):
        clean_orders(pd.DataFrame({"foo": [1, 2]}))
