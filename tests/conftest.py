"""Shared fixture: build a small project (data -> DB -> model) once in a temp folder."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.make_sample_data import generate_and_save  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402
from src.train_model import train  # noqa: E402


@pytest.fixture(scope="session")
def project(tmp_path_factory):
    base = tmp_path_factory.mktemp("project")
    paths = {
        "raw": base / "raw",
        "db": base / "analytics.db",
        "meta": base / "pipeline_meta.json",
        "model": base / "model.joblib",
        "metrics": base / "metrics.json",
    }
    generate_and_save(paths["raw"], n_customers=800, seed=7)
    paths["meta_dict"] = run_pipeline(paths["raw"], paths["db"], paths["meta"], log=lambda m: None)
    paths["metrics_dict"] = train(paths["db"], paths["model"], paths["metrics"], n_repeats=2, log=lambda m: None)
    return paths
