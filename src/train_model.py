"""Train churn models and explain them.

  * Two models: Logistic Regression (simple, explainable baseline) and
    Gradient Boosting (captures non-linear patterns).
  * Class imbalance: churners are the minority, so both models weight the
    classes "balanced" (a missed churner costs as much as a false alarm).
  * Metrics on a held-out 25% test set: ROC AUC, precision, recall, F1,
    confusion matrix, plus "top-decile lift".
  * Permutation feature importance: shuffle one feature at a time and measure
    how much AUC drops. Model-agnostic and easy to explain to a manager.
  * Model choice: keep the simpler logistic regression unless gradient boosting
    beats it by more than 0.005 AUC. The chosen model scores every customer as of the LATEST date, so the
    app can list who is likely to churn in the next 90 days.

Run:  python -m src.train_model
Outputs: data/metrics.json, data/model.joblib, table churn_scores in the DB.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DB_PATH, FEATURES, METRICS_PATH, MODEL_PATH, RANDOM_STATE

THRESHOLD = 0.5
MIN_AUC_GAIN_FOR_COMPLEX_MODEL = 0.005


def _r(x, digits: int = 4) -> float:
    return round(float(x), digits)


def _candidates(random_state: int) -> dict:
    return {
        "logistic_regression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=2000)),
        ]),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.9,
            random_state=random_state),
    }


def _evaluate(y_true: pd.Series, proba: np.ndarray) -> dict:
    pred = (proba >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    k = max(1, int(round(0.1 * len(proba))))
    top = np.argsort(-proba)[:k]
    base_rate = float(np.mean(y_true))
    return {
        "roc_auc": _r(roc_auc_score(y_true, proba)),
        "precision": _r(precision_score(y_true, pred, zero_division=0)),
        "recall": _r(recall_score(y_true, pred, zero_division=0)),
        "f1": _r(f1_score(y_true, pred, zero_division=0)),
        "accuracy": _r(accuracy_score(y_true, pred)),
        "top_decile_lift": _r(np.asarray(y_true)[top].mean() / base_rate if base_rate > 0 else 0.0, 2),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def load_feature_tables(db_path) -> tuple[pd.DataFrame, pd.DataFrame]:
    con = sqlite3.connect(str(db_path))
    try:
        train_df = pd.read_sql_query("SELECT * FROM customer_features", con)
        current_df = pd.read_sql_query("SELECT * FROM current_features", con)
    finally:
        con.close()
    return train_df, current_df


def train(db_path: Path = DB_PATH, model_path: Path = MODEL_PATH, metrics_path: Path = METRICS_PATH,
          random_state: int = RANDOM_STATE, n_repeats: int = 5, log=print) -> dict:
    train_df, current_df = load_feature_tables(db_path)
    if train_df.empty:
        raise ValueError("customer_features is empty - run the pipeline first.")
    X = train_df[FEATURES].apply(pd.to_numeric, errors="coerce")
    medians = X.median().fillna(0.0)
    X = X.fillna(medians)
    y = train_df["churned"].astype(int)
    counts = y.value_counts()
    if len(counts) < 2 or counts.min() < 5:
        raise ValueError(f"Need both churned and active customers (at least 5 each); got {counts.to_dict()}.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y)

    models = _candidates(random_state)
    results = {}
    for name, model in models.items():
        if name == "gradient_boosting":
            model.fit(X_train, y_train, sample_weight=compute_sample_weight("balanced", y_train))
        else:
            model.fit(X_train, y_train)
        results[name] = _evaluate(y_test, model.predict_proba(X_test)[:, 1])
        log(f"[train] {name:20s} AUC={results[name]['roc_auc']:.3f} "
            f"precision={results[name]['precision']:.3f} recall={results[name]['recall']:.3f}")

    # Prefer the simpler, explainable model unless boosting is clearly better.
    gain = results["gradient_boosting"]["roc_auc"] - results["logistic_regression"]["roc_auc"]
    best_name = "gradient_boosting" if gain > MIN_AUC_GAIN_FOR_COMPLEX_MODEL else "logistic_regression"
    best = models[best_name]

    perm = permutation_importance(best, X_test, y_test, scoring="roc_auc",
                                  n_repeats=n_repeats, random_state=random_state)
    churned_mean = X[y == 1].mean()
    active_mean = X[y == 0].mean()
    importance = sorted(
        ({"feature": f,
          "importance_mean": _r(perm.importances_mean[i]),
          "importance_std": _r(perm.importances_std[i]),
          "churned_mean": _r(churned_mean[f], 3),
          "active_mean": _r(active_mean[f], 3)}
         for i, f in enumerate(FEATURES)),
        key=lambda d: d["importance_mean"], reverse=True)

    lr = models["logistic_regression"].named_steps["clf"]
    lr_coefficients = {f: _r(c) for f, c in zip(FEATURES, lr.coef_[0])}

    # Score every customer as of the latest date -> churn risk for the NEXT 90 days.
    Xc = current_df[FEATURES].apply(pd.to_numeric, errors="coerce").fillna(medians)
    scores = current_df[["customer_id", "city", "segment", "top_category", "recency_days",
                         "frequency", "monetary", "avg_order_value"]].copy()
    scores["churn_probability"] = best.predict_proba(Xc)[:, 1].round(4)
    scores["risk_band"] = pd.cut(scores["churn_probability"], bins=[-0.001, 0.4, 0.7, 1.0],
                                 labels=["Low", "Medium", "High"]).astype(str)
    con = sqlite3.connect(str(db_path))
    try:
        scores.to_sql("churn_scores", con, index=False, if_exists="replace")
        con.commit()
    finally:
        con.close()

    metrics = {
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "cutoff_date": str(train_df["as_of_date"].iloc[0]),
        "score_date": str(current_df["as_of_date"].iloc[0]),
        "n_customers": int(len(train_df)),
        "churn_rate": _r(y.mean()),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "threshold": THRESHOLD,
        "class_imbalance_handling": "class_weight='balanced' (LR) and balanced sample weights (GB)",
        "best_model": best_name,
        "model_selection_rule": f"gradient boosting only if its AUC beats logistic regression by "
                                f"more than {MIN_AUC_GAIN_FOR_COMPLEX_MODEL}",
        "models": results,
        "feature_importance": importance,
        "lr_coefficients_standardized": lr_coefficients,
        "risk_band_counts": scores["risk_band"].value_counts().to_dict(),
    }
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best, "model_name": best_name, "features": FEATURES,
                 "medians": medians.to_dict(), "threshold": THRESHOLD}, model_path)
    Path(metrics_path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log(f"[train] best model: {best_name}; saved {model_path.name} and {Path(metrics_path).name}")
    log(f"[train] top churn drivers: {', '.join(d['feature'] for d in importance[:3])}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train churn models")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    args = parser.parse_args()
    train(args.db)


if __name__ == "__main__":
    main()
