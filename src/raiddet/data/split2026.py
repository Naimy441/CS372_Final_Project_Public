"""Split RAID-2026 into a training pool and a fixed test half, by source document.

For the "does a little 2026 text close the gap?" experiments
(``JOBS["adapt2026"]`` in src/kaggle/kjob.py). Every 2026 text was generated
from the title of a RAID *test* human document (``source_id``), and up to five
2026 models share each title. Splitting by ``source_id`` keeps every title on
one side, so no test title is ever seen in training, in any model's version.

Outputs (data/processed/upload/, uploaded to the Kaggle dataset):
* gen2026_pool.parquet       train half: clean texts + their attacked copies (label 1),
                             with ``base_id`` linking an attacked copy to its clean text
* gen2026_test.parquet       test half, clean
* gen2026_test_attacked.parquet  test half, attacked copies
* data/gen2026/split2026.json    the train-half source ids, so evaluation can set
                             thresholds only on RAID human texts whose titles were not trained on

    PYTHONPATH=src python -m raiddet.data.split2026

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

GEN = Path("data/gen2026")
UP = Path("data/processed/upload")


def in_train(source_id: str) -> bool:
    return int(hashlib.sha1(source_id.encode()).hexdigest(), 16) % 2 == 0  # stable 50/50


def main() -> None:
    clean = pd.read_parquet(GEN / "gen2026.parquet")
    att = pd.read_parquet(GEN / "gen2026_attacked.parquet")
    clean["base_id"] = clean["id"]
    att["base_id"] = att["id"].str.rsplit(":", n=1).str[0]
    assert att["base_id"].isin(clean["id"]).all()
    for df in (clean, att):
        df["label"] = 1
        df["train"] = df["source_id"].map(in_train)
    pool = pd.concat([clean[clean["train"]], att[att["train"]]], ignore_index=True).drop(columns="train")
    pool.to_parquet(UP / "gen2026_pool.parquet", index=False)
    clean[~clean["train"]].drop(columns="train").to_parquet(UP / "gen2026_test.parquet", index=False)
    att[~att["train"]].drop(columns="train").to_parquet(UP / "gen2026_test_attacked.parquet", index=False)
    ids = sorted(clean.loc[clean["train"], "source_id"].unique())
    (GEN / "split2026.json").write_text(json.dumps({"train_source_ids": ids}, indent=0))
    t = clean.groupby(["model", "train"]).size().unstack()
    print(t.rename(columns={True: "pool", False: "test"}))
    print(f"sources: {len(ids)} pool / {clean['source_id'].nunique() - len(ids)} test")


if __name__ == "__main__":
    main()
