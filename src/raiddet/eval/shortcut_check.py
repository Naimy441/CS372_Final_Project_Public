"""Formatting-shortcut check: how far can a detector get without reading any words?

Trains a logistic regression on 14 surface features only (length, line breaks,
spacing, quote/dash characters, digit and comma rates, ...) on RAID train, sets
the threshold at 5% FPR on clean RAID-test human texts, and reports TPR on RAID
and RAID-2026 - once on raw text and once after ``textnorm.normalize``.

A high score on raw text means detectors can learn *how the data was collected*
(web-scraped human text keeps its layout, AI text doesn't) instead of who wrote
it. This check is why every detector in the project sees normalized text.

    PYTHONPATH=src python -m raiddet.eval.shortcut_check     # -> results/final/shortcut_check.csv

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from raiddet.detect.textnorm import normalize

UP = Path("data/processed/upload")
OUT = Path("results/final")


def surface_features(s: pd.Series) -> pd.DataFrame:
    w = s.str.split().str.len().clip(lower=1)
    return pd.DataFrame({
        "log_words": np.log(w),
        "newlines": s.str.count("\n") / w,
        "single_newline_wraps": s.str.count(r"[^\n]\n[^\n]") / w,
        "blank_lines": s.str.count("\n\n") / w,
        "em_dashes": s.str.count("—") / w,
        "curly_quotes": s.str.count("[“”’‘]") / w,
        "straight_quotes": s.str.count("[\"']") / w,
        "double_spaces": s.str.count("  ") / w,
        "space_before_punct": s.str.count(r" [,.;:!?]") / w,
        "non_ascii": s.map(lambda t: sum(ord(c) > 127 for c in t)) / w,
        "chars_per_word": s.str.len() / w,
        "digits": s.str.count(r"\d") / w,
        "commas": s.str.count(",") / w,
        "hyphens": s.str.count("-") / w,
    })


def evaluate(form: str, f) -> list[dict]:
    train = pd.concat([pd.read_parquet(p) for p in sorted(UP.glob("raid_train_*.parquet"))])
    train = train.sample(40_000, random_state=0)
    test = pd.read_parquet(UP / "raid_test.parquet")
    gen = pd.read_parquet(UP / "gen2026.parquet")
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(surface_features(train["generation"].map(f)), train["label"])
    score = lambda s: model.decision_function(surface_features(s.map(f)))  # noqa: E731
    clean = test[test["attack"] == "none"]
    thr = np.quantile(score(clean.loc[clean["label"] == 0, "generation"]), 0.95, method="higher")
    groups = {"RAID 2023 (clean)": clean[clean["label"] == 1], "RAID-2026 (all models)": gen,
              **{f"2026: {m}": d for m, d in gen.groupby("model")}}
    rows = [{"text": form, "set": k, "n": len(d), "tpr@5%fpr": float((score(d["generation"]) > thr).mean())}
            for k, d in groups.items()]
    coef = pd.Series(model[-1].coef_[0], index=surface_features(train["generation"].head(3)).columns)
    print(f"{form}: strongest features", coef.abs().sort_values().tail(3).round(2).to_dict())
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(evaluate("raw", lambda t: t) + evaluate("normalized", normalize))
    table.to_csv(OUT / "shortcut_check.csv", index=False)
    print(table.pivot(index="set", columns="text", values="tpr@5%fpr").round(3))


if __name__ == "__main__":
    main()
