"""Stream RAID's train.csv from Hugging Face and keep a reproducible sample.

The full train split is ~11.8 GB, more than fits on the dev laptop, so I never
store it. I read it in chunks over HTTP and keep:

* every human-written row (all attacks) -> needed for prompts and for setting
  the 5%-FPR threshold on human text;
* a deterministic ~6% sample of machine-generated rows, chosen by hashing the
  row id so the sample is identical on every run.

Output: data/raw/raid_sample.parquet

Usage:
    python -m raiddet.data.stream_raid --rate 60 --out data/raw/raid_sample.parquet

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import pandas as pd
import requests

RAID_TRAIN_URL = "https://huggingface.co/datasets/liamdugan/raid/resolve/main/train.csv"
COLUMNS = [
    "id", "adv_source_id", "source_id", "model", "decoding",
    "repetition_penalty", "attack", "domain", "title", "prompt", "generation",
]


def keep_row(row_id: str, rate_per_mille: int) -> bool:
    """Deterministic Bernoulli sample: keep if md5(id) mod 1000 < rate."""
    h = int(hashlib.md5(row_id.encode()).hexdigest()[:8], 16)
    return h % 1000 < rate_per_mille


def sample_chunk(chunk: pd.DataFrame, rate_per_mille: int) -> pd.DataFrame:
    is_human = chunk["model"] == "human"
    sampled = chunk["id"].astype(str).map(lambda i: keep_row(i, rate_per_mille))
    return chunk[is_human | sampled]


def stream_sample(url: str, rate_per_mille: int, chunksize: int = 50_000) -> pd.DataFrame:
    kept, seen, t0 = [], 0, time.time()
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        resp.raw.decode_content = True
        reader = pd.read_csv(resp.raw, chunksize=chunksize, usecols=COLUMNS, dtype=str)
        for chunk in reader:
            seen += len(chunk)
            kept.append(sample_chunk(chunk, rate_per_mille))
            n_kept = sum(len(k) for k in kept)
            print(f"rows seen {seen:,}  kept {n_kept:,}  ({time.time() - t0:.0f}s)", flush=True)
    return pd.concat(kept, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=RAID_TRAIN_URL)
    ap.add_argument("--rate", type=int, default=60, help="AI rows kept per 1000")
    ap.add_argument("--out", default="data/raw/raid_sample.parquet")
    args = ap.parse_args()

    df = stream_sample(args.url, args.rate)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"wrote {len(df):,} rows to {out}")
    print(df.groupby(["model"]).size().to_string())


if __name__ == "__main__":
    main()
