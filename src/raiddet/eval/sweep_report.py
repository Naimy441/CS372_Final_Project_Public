"""Summarise a sweep: one row per run plus training-curve plots.

For each run the threshold is set at 5% FPR on the *full* validation set's
human texts (20k rows), then applied to validation and to the RAID test split.
Model selection uses validation only; test is reported for reference.

    PYTHONPATH=src python -m raiddet.eval.sweep_report results/sweeps/hp

Writes <sweep>/sweep_table.csv and <sweep>/curves.png.
AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from raiddet.eval.metrics import threshold_at_fpr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def tpr(df: pd.DataFrame, thr: float) -> float:
    ai = df[df["label"] == 1]
    return float((ai["score"] > thr).mean())


def run_row(run: Path) -> dict:
    cfg = json.loads((run / "config.json").read_text())
    summ = json.loads((run / "summary.json").read_text())
    val = pd.read_parquet(run / "scores_val.parquet")
    test = pd.read_parquet(run / "scores_test.parquet")
    thr = threshold_at_fpr(val.loc[val["label"] == 0, "score"].to_numpy(), 0.05)
    t_none, t_att = test[test["attack"] == "none"], test[test["attack"] != "none"]
    test_fpr = float((test.loc[test["label"] == 0, "score"] > thr).mean())
    return {
        "run": run.name, "mode": cfg["mode"], "lr": cfg["lr"], "lora_r": cfg.get("lora_r"),
        "optim": cfg["optim"], "train_attacks": cfg.get("train_attacks"),
        "trainable_params": cfg.get("trainable_params"),
        "val_tpr@5%fpr": tpr(val, thr),
        "val_auroc": roc_auc_score(val["label"], val["score"]),
        "test_tpr@5%fpr": tpr(test, thr),
        "test_fpr_realised": test_fpr,
        "test_auroc": roc_auc_score(test["label"], test["score"]),
        "test_tpr_no_attack": tpr(t_none, thr) if len(t_none) else np.nan,
        "test_tpr_attacked": tpr(t_att, thr) if len(t_att) else np.nan,
        "train_s": summ["train_seconds"],
        "infer_texts_per_s": summ["inference"]["test"]["texts_per_s"],
    }


def curves(runs: list[Path], out: Path) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    for run in runs:
        h = pd.DataFrame(json.loads((run / "history.json").read_text()))
        a1.plot(h["step"], h["train_loss"], marker=".", label=run.name)
        a2.plot(h["step"], h["tpr@5%fpr"], marker=".", label=run.name)
    a1.set(title="Training loss (running mean)", xlabel="step", ylabel="cross-entropy")
    a2.set(title="Validation TPR at 5% FPR (3k-text sample)", xlabel="step", ylabel="TPR")
    for a in (a1, a2):
        a.grid(alpha=0.3)
    a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    sweep = Path(sys.argv[1])
    runs = sorted(p for p in sweep.iterdir() if (p / "summary.json").exists())
    table = pd.DataFrame([run_row(r) for r in runs]).sort_values("val_tpr@5%fpr", ascending=False)
    table.to_csv(sweep / "sweep_table.csv", index=False)
    curves(runs, sweep / "curves.png")
    cols = ["run", "val_tpr@5%fpr", "val_auroc", "test_tpr@5%fpr", "test_fpr_realised",
            "test_tpr_no_attack", "test_tpr_attacked", "trainable_params", "train_s"]
    print(table[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
