"""Ask engine: matching, parameter extraction, safety, never crashing."""
import pandas as pd
import pytest

from src.ask_engine import PARAM_KEYS, TEMPLATES, AskEngine
from src.sql_guard import run_readonly_query, validate_sql


@pytest.fixture(scope="module")
def engine(project):
    return AskEngine(project["db"])


def test_library_size_and_unique_ids():
    ids = [t.id for t in TEMPLATES]
    assert len(ids) >= 25
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("template", TEMPLATES, ids=[t.id for t in TEMPLATES])
def test_every_template_is_safe_and_runs(project, template):
    validate_sql(template.sql)
    params = {k: None for k in PARAM_KEYS}
    params["limit"] = template.default_limit
    df = run_readonly_query(project["db"], template.sql, params)
    assert isinstance(df, pd.DataFrame) and len(df.columns) > 0


@pytest.mark.parametrize("template", TEMPLATES, ids=[t.id for t in TEMPLATES])
def test_every_template_runs_with_filters(project, template):
    params = {"year": "2024", "month": "03", "city": "Mumbai", "category": "Books", "limit": 3}
    df = run_readonly_query(project["db"], template.sql, params)
    assert isinstance(df, pd.DataFrame)


def test_top_customers_in_city(engine):
    res = engine.answer("top 5 customers in Mumbai")
    assert res["status"] == "ok"
    assert res["template_id"] == "top_customers"
    assert res["params"]["limit"] == 5 and res["params"]["city"] == "Mumbai"
    assert 0 < len(res["data"]) <= 5
    assert (res["data"]["city"] == "Mumbai").all()
    assert "SELECT" in res["sql"]


def test_year_and_category_extraction(engine):
    res = engine.answer("Electronics revenue in March 2024")
    assert res["status"] == "ok" and res["template_id"] == "total_revenue"
    assert res["params"] == {"category": "Electronics", "year": "2024", "month": "03"}


def test_fuzzy_city_typo(engine):
    _, params = engine.parse("churn rate in mumbay")
    assert params.get("city") == "Mumbai"
    _, params = engine.parse("revenue for bangalore")
    assert params.get("city") == "Bengaluru"


def test_fuzzy_matching_avoids_false_positives(engine):
    _, params = engine.parse("do discounts boost sales in june")   # boost~books, june~pune
    assert "category" not in params and "city" not in params
    assert params.get("month") == "06"


def test_grouping_questions(engine):
    assert engine.answer("churn rate by city")["template_id"] == "churn_by_city"
    assert engine.answer("revenue by category")["template_id"] == "revenue_by_category"
    assert engine.answer("monthly revenue in 2023")["template_id"] == "revenue_by_month"


def test_low_confidence_returns_three_suggestions(engine):
    res = engine.answer("what is the weather like on mars tomorrow")
    assert res["status"] == "suggest"
    assert len(res["suggestions"]) == 3
    assert res["data"].empty


@pytest.mark.parametrize("question", [None, "", "   ", "?!?!", "🙂🙂", "1234567", "x" * 5000,
                                      "'; DROP TABLE orders; --", "SELECT * FROM orders", 42])
def test_never_crashes(engine, project, question):
    res = engine.answer(question)
    assert res["status"] in {"ok", "suggest", "error"}
    assert run_readonly_query(project["db"], "SELECT COUNT(*) AS n FROM orders")["n"].iloc[0] > 0


def test_missing_database_does_not_crash(tmp_path):
    engine = AskEngine(tmp_path / "does_not_exist.db")
    res = engine.answer("total revenue")
    assert res["status"] == "error"
    assert res["message"]
