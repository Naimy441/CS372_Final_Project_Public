"""Turn detector scores into per-generator tables and a chart.

Works for any detector: give it a parquet with columns
    label, model, source ("raid" | "gen2026"), attack, domain, <score columns>
and the names of the score columns (higher = AI; prefix a column with '-' to
negate it, e.g. '-binoculars' because low Binoculars means AI).

For each detector the threshold is set once, at 5% FPR on RAID's human texts,
and then applied to every generator - the way a deployed detector would meet a
model it has never seen.

Usage:
    python -m raiddet.eval.report --scores results/published_pilot/joined.parquet \
        --detectors rb_gpt2,rb_cgpt --name published_pilot

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from raiddet.eval.metrics import threshold_at_fpr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RAID_ERA = "2023 (RAID)"


def score_col(df: pd.DataFrame, det: str) -> np.ndarray:
    return -df[det[1:]].to_numpy(float) if det.startswith("-") else df[det].to_numpy(float)


def per_generator(df: pd.DataFrame, det: str, fpr: float = 0.05,
                  group: str = "model") -> pd.DataFrame:
    s = score_col(df, det)
    human_mask = (df["label"] == 0).to_numpy()
    thr = threshold_at_fpr(s[human_mask], fpr)
    rows = []
    ai = df[df["label"] == 1]
    for key, g in ai.groupby(group):
        gs = s[g.index]
        y = np.r_[np.zeros(human_mask.sum()), np.ones(len(gs))]
        rows.append({
            "detector": det, group: key,
            "era": RAID_ERA if (g["source"] == "raid").all() else "2026 (ours)",
            "n": len(g),
            f"tpr@{int(fpr * 100)}%fpr": float((gs > thr).mean()),
            "auroc": float(roc_auc_score(y, np.r_[s[human_mask], gs])),
        })
    return pd.DataFrame(rows)


def plot(table: pd.DataFrame, metric: str, out: Path, title: str) -> None:
    dets = table["detector"].unique()
    fig, axes = plt.subplots(1, len(dets), figsize=(6 * len(dets), 4.5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, det in zip(axes, dets):
        t = table[table["detector"] == det].sort_values(["era", metric])
        colors = ["#9aa5b1" if e == RAID_ERA else "#d9534f" for e in t["era"]]
        ax.barh(t["model"], t[metric], color=colors)
        ax.set_title(det.lstrip("-"))
        ax.set_xlim(0, 1)
        ax.set_xlabel(metric)
        ax.grid(axis="x", alpha=0.3)
    axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#9aa5b1"),
                            plt.Rectangle((0, 0), 1, 1, color="#d9534f")],
                   labels=[RAID_ERA, "2026 (ours)"], loc="lower right")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--detectors", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    df = pd.read_parquet(args.scores).reset_index(drop=True)
    table = pd.concat([per_generator(df, d) for d in args.detectors.split(",")])
    out = Path(args.out_dir) / args.name
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "per_generator.csv", index=False)
    metric = "tpr@5%fpr"
    plot(table, metric, out / "per_generator_tpr.png",
         "Share of AI texts caught at 5% false-positive rate (threshold set on RAID human text)")
    summary = table.groupby(["detector", "era"])[[metric, "auroc"]].mean().round(3)
    summary.to_csv(out / "era_summary.csv")
    print(table.round(3).to_string(index=False))
    print(summary.to_string())


if __name__ == "__main__":
    main()
