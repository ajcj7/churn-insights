"""Model outputs: metrics file, saved model, scores table."""
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd

from src.config import FEATURES


def test_metrics_file_has_everything(project):
    m = json.loads(project["metrics"].read_text())
    assert set(m["models"]) == {"logistic_regression", "gradient_boosting"}
    assert m["best_model"] in m["models"]
    for name, res in m["models"].items():
        for key in ["roc_auc", "precision", "recall", "f1", "accuracy", "confusion_matrix", "top_decile_lift"]:
            assert key in res, (name, key)
        assert 0 <= res["precision"] <= 1 and 0 <= res["recall"] <= 1
        assert int(np.sum(res["confusion_matrix"])) == m["test_size"]
    assert len(m["feature_importance"]) == len(FEATURES)
    assert {d["feature"] for d in m["feature_importance"]} == set(FEATURES)


def test_model_beats_random(project):
    m = project["metrics_dict"]
    assert m["models"][m["best_model"]]["roc_auc"] > 0.65
    assert m["models"][m["best_model"]]["top_decile_lift"] > 1.2


def test_saved_model_predicts(project):
    bundle = joblib.load(project["model"])
    assert bundle["features"] == FEATURES
    con = sqlite3.connect(str(project["db"]))
    try:
        X = pd.read_sql_query("SELECT * FROM current_features", con)[FEATURES].fillna(0).head(25)
    finally:
        con.close()
    proba = bundle["model"].predict_proba(X)[:, 1]
    assert proba.shape == (25,) and ((proba >= 0) & (proba <= 1)).all()


def test_scores_table(project):
    con = sqlite3.connect(str(project["db"]))
    try:
        scores = pd.read_sql_query("SELECT * FROM churn_scores", con)
        n_current = pd.read_sql_query("SELECT COUNT(*) AS n FROM current_features", con)["n"].iloc[0]
    finally:
        con.close()
    assert len(scores) == n_current
    assert scores["churn_probability"].between(0, 1).all()
    assert set(scores["risk_band"]) <= {"Low", "Medium", "High"}
    assert scores["customer_id"].is_unique
