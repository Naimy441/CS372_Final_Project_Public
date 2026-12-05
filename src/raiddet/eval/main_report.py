"""Final-model report: training curves and the raw-vs-normalized comparison.

1. results/final/main_training_curves.png - training loss, validation
   TPR@5%FPR and AUROC, and learning rate against step for the final run
   (results/final/ours/history.json).
2. results/final/raw_vs_norm.csv - the formatting-shortcut experiment on the
   detector itself. Two LoRA runs, identical except for the text they were
   trained on (raw vs normalized; 20k texts each, results/final/norm_compare/),
   are each scored on raw and on normalized test text. A model that leans on
   layout loses a lot when the layout is taken away; one trained on normalized
   text should not care. Each cell uses its own threshold at 5% FPR on clean
   RAID-test human texts of the same text form.
3. results/final/paper_reproduction.csv - the RAID paper's Table 15 numbers for
   the two published RoBERTa detectors next to my re-run of the same
   detectors on my RAID test sample, on raw text as in the paper
   (results/published_pilot/, scored before normalization was introduced).

    PYTHONPATH=src python -m raiddet.eval.main_report

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("results/final")


def curves(run: Path, path: Path) -> None:
    h = pd.DataFrame(json.loads((run / "history.json").read_text()))
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(h["step"], h["train_loss"], marker="o")
    ax[0].set(title="Training loss (mean over last 500 steps)", xlabel="step", ylabel="cross-entropy")
    ax[1].plot(h["step"], 100 * h["tpr@5%fpr"], marker="o", label="TPR @ 5% FPR")
    ax[1].plot(h["step"], 100 * h["auroc"], marker="s", label="AUROC")
    best = h.loc[h["tpr@5%fpr"].idxmax()]
    ax[1].axvline(best["step"], color="grey", ls=":", label=f"best checkpoint (step {int(best['step'])})")
    ax[1].set(title="Validation (4,000-text RAID val subset)", xlabel="step", ylabel="%")
    ax[1].legend(fontsize=8)
    ax[2].plot(h["step"], h["lr"], marker="o")
    ax[2].set(title="Learning rate (warm-up + cosine)", xlabel="step")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def tpr_at_5(df: pd.DataFrame, humans: pd.Series) -> float:
    thr = np.quantile(humans, 0.95, method="higher")
    return float((df["score"] > thr).mean())


def raw_vs_norm(root: Path) -> pd.DataFrame:
    rows = []
    for trained, other in [("lora_raw", "norm"), ("lora_norm", "raw")]:
        own = "raw" if trained == "lora_raw" else "norm"
        for form, suffix in [(own, ""), (other, f"__{other}")]:
            test = pd.read_parquet(root / trained / f"scores_test{suffix}.parquet")
            gen = pd.read_parquet(root / trained / f"scores_gen2026{suffix}.parquet")
            clean = test[test["attack"] == "none"]
            hum = clean.loc[clean["label"] == 0, "score"]
            row = {"trained_on": trained.split("_")[1], "scored_on": form,
                   "RAID 2023 clean": tpr_at_5(clean[clean["label"] == 1], hum),
                   "RAID-2026 clean": tpr_at_5(gen, hum)}
            row.update({f"2026: {m}": tpr_at_5(g, hum) for m, g in gen.groupby("model")})
            rows.append(row)
    return pd.DataFrame(rows)


def reproduction() -> pd.DataFrame:
    paper = pd.read_csv("docs/reference/raid_paper_table15_by_model.csv").set_index("detector")
    ours = pd.read_csv("results/published_pilot/per_generator.csv")
    ours = ours[ours["era"] == "2023 (RAID)"].pivot(index="detector", columns="model", values="tpr@5%fpr") * 100
    total = pd.read_csv("results/published_pilot/era_summary.csv").query("era == '2023 (RAID)'")
    ours["total"] = total.set_index("detector")["tpr@5%fpr"] * 100
    rows = []
    for name, ref in [("rb_gpt2", "R-B GPT2"), ("rb_cgpt", "R-B CGPT")]:
        for col in paper.columns:
            rows.append({"detector": ref, "generator": col, "paper": paper.loc[ref, col],
                         "ours": round(float(ours.loc[name, col]), 1)})
    t = pd.DataFrame(rows)
    t["diff"] = (t["ours"] - t["paper"]).round(1)
    return t


def main() -> None:
    curves(OUT / "ours", OUT / "main_training_curves.png")
    t = raw_vs_norm(OUT / "norm_compare")
    t.to_csv(OUT / "raw_vs_norm.csv", index=False)
    r = reproduction()
    r.to_csv(OUT / "paper_reproduction.csv", index=False)
    print(r[r["generator"] == "total"].to_string(index=False))
    print("median |diff| per generator:", r[r["generator"] != "total"].groupby("detector")["diff"].apply(
        lambda d: d.abs().median()).to_dict())
    pd.set_option("display.width", 200)
    print((t.set_index(["trained_on", "scored_on"]) * 100).round(1))


if __name__ == "__main__":
    main()
