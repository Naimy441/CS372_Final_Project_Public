"""Write compact copies of the splits and evaluation sets for GPU jobs.

Colab's upload endpoint rejected the 142 MB training parquet (HTTP 400/500),
so I keep only the columns training and evaluation use, compress with zstd,
and split the training set into parts. finetune.py reads raid_train*.parquet.
The same folder is uploaded as the private Kaggle dataset.

Also:
* drops the few val/test texts that occur verbatim in train (RAID contains
  some duplicated human documents under different source ids; 34 of 20k);
* writes labelled 2026 evaluation files (every 2026 text is AI, label 1);
* rebuilds raid_test from the *full* sampled test split: every clean text
  (1,382 human + 2,873 AI) plus, for each of the 11 attacks, 500 human and
  800 AI texts. The capped 20k test file kept only ~540 clean human texts,
  too few to set a 5%-FPR threshold reliably.

    PYTHONPATH=src python -m raiddet.data.make_upload    # -> data/processed/upload/

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from raiddet.data.splits import add_split_column

SRC = Path("data/processed")
GEN = Path("data/gen2026")
OUT = SRC / "upload"
KEEP = ["id", "generation", "label", "model", "domain", "attack", "decoding", "repetition_penalty"]
TRAIN_PARTS = 2
ATTACKED_PER_CLASS = {0: 500, 1: 800}  # per attack, human / AI


def raid_eval(seed: int = 372) -> pd.DataFrame:
    raw = pd.read_parquet("data/raw/raid_sample.parquet")
    test = add_split_column(raw)
    test = test[test["split"] == "test"].assign(label=lambda d: (d["model"] != "human").astype(int))
    parts = [test[test["attack"] == "none"]]
    for _, g in test[test["attack"] != "none"].groupby("attack"):
        for lab, n in ATTACKED_PER_CLASS.items():
            gl = g[g["label"] == lab]
            parts.append(gl.sample(min(n, len(gl)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


def slim(df: pd.DataFrame) -> pd.DataFrame:
    return df[[c for c in KEEP if c in df.columns]]


def write(df: pd.DataFrame, path: Path) -> None:
    df.to_parquet(path, index=False, compression="zstd", compression_level=9)
    print(f"{path}  {len(df):,} rows  {path.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.parquet"):
        old.unlink()
    train = slim(pd.read_parquet(SRC / "raid_train.parquet"))
    seen = set(train["generation"])
    for i, part in enumerate(np.array_split(np.arange(len(train)), TRAIN_PARTS)):
        write(train.iloc[part], OUT / f"raid_train_{i}.parquet")
    for s in ["val", "test"]:
        df = slim(raid_eval() if s == "test" else pd.read_parquet(SRC / f"raid_{s}.parquet"))
        dup = df["generation"].isin(seen)
        print(f"{s}: dropping {dup.sum()} texts that also occur in train")
        write(df[~dup], OUT / f"raid_{s}.parquet")
    for name in ["gen2026", "gen2026_attacked"]:
        df = pd.read_parquet(GEN / f"{name}.parquet").assign(label=1)
        write(slim(df), OUT / f"{name}.parquet")


if __name__ == "__main__":
    main()
