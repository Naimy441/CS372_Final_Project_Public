"""Deterministic train/val/test split for RAID, grouped by source document.

Every RAID row carries a ``source_id``: the human document it was derived from.
All generations, decodings and attacks that share a source_id go to the same
split, so the detector never sees a test title during training.

Ratios: 80% train / 10% validation / 10% test (by source_id hash).

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import hashlib

import pandas as pd

SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}


def split_of(source_id: str, salt: str = "raiddet") -> str:
    """Map a source_id to 'train' | 'val' | 'test' with a stable hash."""
    h = int(hashlib.sha1(f"{salt}:{source_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < SPLIT_RATIOS["train"]:
        return "train"
    if h < SPLIT_RATIOS["train"] + SPLIT_RATIOS["val"]:
        return "val"
    return "test"


def add_split_column(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["split"] = df["source_id"].astype(str).map(split_of)
    return df
