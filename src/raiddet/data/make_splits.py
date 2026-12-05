"""Turn the RAID sample into labelled train / val / test files for detectors.

Split is by source document (see ``splits.py``): 80 / 10 / 10. Label 1 = AI,
0 = human. Human texts keep their attacked versions too, labelled human, as in
RAID, so a detector can't learn "odd characters = AI".

Train is capped and class-balanced to keep fine-tuning affordable on a T4;
val and test keep RAID's natural mix (capped for speed).

Outputs (data/processed/):
    raid_train.parquet  raid_val.parquet  raid_test.parquet
    split_summary.csv   counts per split x label x attack

Usage:
    python -m raiddet.data.make_splits --train-per-class 60000 --eval-cap 20000

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from raiddet.data.splits import add_split_column

KEEP = ["id", "source_id", "model", "decoding", "repetition_penalty", "attack",
        "domain", "title", "generation", "label"]


def label_and_split(raid: pd.DataFrame) -> pd.DataFrame:
    raid = raid[raid["generation"].notna() & (raid["generation"].str.strip() != "")]
    raid = raid.assign(label=(raid["model"] != "human").astype(int))
    return add_split_column(raid)


def balanced(df: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    parts = [g.sample(min(per_class, len(g)), random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def capped(df: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    return df.sample(min(cap, len(df)), random_state=seed).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raid", default="data/raw/raid_sample.parquet")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--train-per-class", type=int, default=60_000)
    ap.add_argument("--eval-cap", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=372)
    args = ap.parse_args()

    df = label_and_split(pd.read_parquet(args.raid))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sets = {
        "train": balanced(df[df.split == "train"], args.train_per_class, args.seed),
        "val": capped(df[df.split == "val"], args.eval_cap, args.seed),
        "test": capped(df[df.split == "test"], args.eval_cap, args.seed),
    }
    rows = []
    for name, d in sets.items():
        d[KEEP].to_parquet(out / f"raid_{name}.parquet", index=False)
        c = d.groupby(["label", "attack"]).size().rename("n").reset_index()
        rows.append(c.assign(split=name))
        print(f"{name}: {len(d):,} rows, AI share {d.label.mean():.2f}")
    pd.concat(rows).to_csv(out / "split_summary.csv", index=False)


if __name__ == "__main__":
    main()
