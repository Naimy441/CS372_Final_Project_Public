"""Run published, off-the-shelf detectors from the RAID paper on my data.

The RAID paper reports these open detectors (Table 15/16, saved in
docs/reference/). Re-running them on *my* test split, with *my* threshold
rule, gives a controlled comparison against my own detector instead of
comparing numbers from different test sets.

    R-B GPT2  openai-community/roberta-base-openai-detector  (OpenAI, GPT-2 output)
    R-B CGPT  Hello-SimpleAI/chatgpt-detector-roberta         (HC3, ChatGPT answers)

Output: parquet with id plus one column per detector holding P(AI).

    PYTHONPATH=src python -m raiddet.detect.published_detectors \
        --input data/processed/score_pilot.parquet --output results/published/scores.parquet

Runs on CUDA, Apple MPS or CPU (both models are RoBERTa-base, 125M params).
AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:  # same folder on Kaggle/Colab; package import when run with -m locally
    from textnorm import maybe_normalize
except ImportError:
    from raiddet.detect.textnorm import maybe_normalize

DETECTORS = {
    "rb_gpt2": "openai-community/roberta-base-openai-detector",
    "rb_cgpt": "Hello-SimpleAI/chatgpt-detector-roberta",
}
# label names that mean "machine-written" in each model's config
AI_LABEL_NAMES = {"fake", "chatgpt", "ai", "machine", "generated"}


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def ai_index(model) -> int:
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    hits = [i for i, name in id2label.items() if name in AI_LABEL_NAMES]
    if len(hits) != 1:
        raise ValueError(f"can't tell which label is AI: {id2label}")
    return hits[0]


@torch.inference_mode()
def run_detector(model_id: str, texts: list[str], batch: int, max_len: int, dev: str) -> list[float]:
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id).to(dev).eval()
    if dev == "cuda":
        model = model.half()
    k = ai_index(model)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # less padding
    out = [0.0] * len(texts)
    t0 = time.time()
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        enc = tok([texts[i] for i in idx], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt").to(dev)
        p = torch.softmax(model(**enc).logits.float(), -1)[:, k].cpu().tolist()
        for i, v in zip(idx, p):
            out[i] = v
        if (s // batch) % 50 == 0:
            print(f"  {model_id}: {s + len(idx)}/{len(texts)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"  {model_id}: {len(texts) / (time.time() - t0):.1f} texts/s")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--detectors", default=",".join(DETECTORS))
    a = ap.parse_args()

    df = pd.read_parquet(a.input)
    texts = maybe_normalize(df["generation"].fillna("").tolist())  # NORMALIZE=0: raw text
    dev = device()
    print(f"{len(df)} texts on {dev}")
    out = df[["id"]].copy()
    for name in a.detectors.split(","):
        out[name] = run_detector(DETECTORS[name], texts, a.batch, a.max_len, dev)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.output, index=False)
    print(f"-> {a.output}")


if __name__ == "__main__":
    main()
