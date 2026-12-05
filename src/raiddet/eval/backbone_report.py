"""Backbone control: is ModernBERT the reason, or would RoBERTa do as well?

RoBERTa-base trained with exactly the main recipe (LoRA r16, 2 epochs, 120k
normalized RAID training texts, lr 3e-4, early stopping on validation TPR;
Kaggle job ``review``, lane 0), scored on the same test sets. Same metric as the
headline: TPR at the threshold that flags 5% of clean RAID-test human texts,
each model at its own threshold. 95% bootstrap intervals over AI texts, and over
pairs for the difference (both models scored the same texts).

    PYTHONPATH=src python -m raiddet.eval.backbone_report
-> results/final/roberta/comparison.csv

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RUNS = {"ModernBERT-base (mine)": Path("results/final/ours"), "RoBERTa-base": Path("results/final/roberta")}
OUT = Path("results/final/roberta/comparison.csv")
RNG = np.random.default_rng(372)


def hits(d: Path) -> dict[str, pd.Series]:
    """Per-text 0/1 'called AI' for each evaluation set, indexed by text id."""
    t = pd.read_parquet(d / "scores_test.parquet")
    g = pd.read_parquet(d / "scores_gen2026.parquet")
    ga = pd.read_parquet(d / "scores_gen2026_attacked.parquet")
    clean, att = t[t["attack"] == "none"], t[t["attack"] != "none"]
    thr = float(np.quantile(clean.loc[clean["label"] == 0, "score"], 0.95, method="higher"))
    sets = {"RAID clean": clean[clean["label"] == 1], "RAID attacked": att[att["label"] == 1],
            "RAID attacked humans (FPR)": att[att["label"] == 0],
            "2026 clean": g, "2026 attacked": ga}
    sets |= {f"2026 {m}": g[g["model"] == m] for m in sorted(g["model"].unique())}
    return {k: (v.set_index("id")["score"] > thr).astype(float) for k, v in sets.items()}


def ci(x: np.ndarray, n: int = 2000) -> tuple[float, float]:
    means = x[RNG.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    a, b = (hits(d) for d in RUNS.values())
    rows = []
    for k in a:
        x, y = a[k].align(b[k], join="inner")
        rows.append({"set": k, "n": len(x),
                     "ModernBERT": x.mean(), "ModernBERT lo": ci(x.to_numpy())[0], "ModernBERT hi": ci(x.to_numpy())[1],
                     "RoBERTa": y.mean(), "RoBERTa lo": ci(y.to_numpy())[0], "RoBERTa hi": ci(y.to_numpy())[1],
                     "diff": x.mean() - y.mean(),
                     "diff lo": ci((x - y).to_numpy())[0], "diff hi": ci((x - y).to_numpy())[1]})
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    pd.set_option("display.width", 200)
    print(out.set_index("set").drop(columns="n").mul(100).round(1))


if __name__ == "__main__":
    main()
