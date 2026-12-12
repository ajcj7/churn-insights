"""Measure how well the Ask engine matches questions to templates.

eval/questions.csv holds 30 questions written DIFFERENTLY from the template
examples (so this is a fair test), the template we expect, and the
parameters we expect to be extracted. NONE = out-of-scope: the engine should
refuse and show suggestions instead of guessing.

Run:  python eval/run_eval.py
Writes eval/results.json and prints accuracy + every miss.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ask_engine import AskEngine  # noqa: E402
from src.bootstrap import ensure_artifacts  # noqa: E402
from src.config import DB_PATH  # noqa: E402

QUESTIONS = ROOT / "eval" / "questions.csv"
RESULTS = ROOT / "eval" / "results.json"


def parse_expected(text) -> dict:
    if not isinstance(text, str) or not text.strip():
        return {}
    pairs = (p.split("=", 1) for p in text.split(";") if "=" in p)
    return {k.strip(): v.strip() for k, v in pairs}


def evaluate(db_path=DB_PATH, questions_path=QUESTIONS) -> dict:
    engine = AskEngine(db_path)
    df = pd.read_csv(questions_path, dtype=str, keep_default_na=False)
    rows = []
    for _, r in df.iterrows():
        res = engine.answer(r["question"])
        predicted = res["template_id"] if res["status"] == "ok" else "NONE"
        expected_params = parse_expected(r["expected_params"])
        got = {k: str(v) for k, v in res.get("params", {}).items()}
        params_ok = all(got.get(k, "").lower() == v.lower() for k, v in expected_params.items())
        rows.append({
            "question": r["question"], "expected": r["expected_template"], "predicted": predicted,
            "confidence": res["confidence"], "template_ok": predicted == r["expected_template"],
            "expected_params": expected_params, "extracted_params": got,
            "params_ok": params_ok if expected_params else None,
        })
    out = pd.DataFrame(rows)
    with_params = out[out["params_ok"].notna()]
    in_scope = out[out["expected"] != "NONE"]
    summary = {
        "n_questions": int(len(out)),
        "template_accuracy": round(float(out["template_ok"].mean()), 4),
        "in_scope_accuracy": round(float(in_scope["template_ok"].mean()), 4),
        "out_of_scope_rejected": int((out[out["expected"] == "NONE"]["predicted"] == "NONE").sum()),
        "out_of_scope_total": int((out["expected"] == "NONE").sum()),
        "param_accuracy": round(float(with_params["params_ok"].astype(bool).mean()), 4) if len(with_params) else None,
        "n_with_params": int(len(with_params)),
        "threshold": engine.threshold,
        "details": rows,
    }
    return summary


def main() -> None:
    ensure_artifacts(log=lambda m: None)
    summary = evaluate()
    RESULTS.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"Questions:                 {summary['n_questions']}")
    print(f"Template accuracy (all):   {summary['template_accuracy']:.1%}")
    print(f"In-scope accuracy:         {summary['in_scope_accuracy']:.1%}")
    print(f"Out-of-scope rejected:     {summary['out_of_scope_rejected']}/{summary['out_of_scope_total']}")
    if summary["param_accuracy"] is not None:
        print(f"Parameter accuracy:        {summary['param_accuracy']:.1%} "
              f"(on {summary['n_with_params']} questions with parameters)")
    misses = [d for d in summary["details"] if not d["template_ok"] or d["params_ok"] is False]
    if misses:
        print("\nMisses:")
        for d in misses:
            print(f"  - {d['question']!r}: expected {d['expected']} {d['expected_params'] or ''}, "
                  f"got {d['predicted']} {d['extracted_params'] or ''} (confidence {d['confidence']:.2f})")
    print(f"\nSaved {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
