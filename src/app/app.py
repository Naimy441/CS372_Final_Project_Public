"""Gradio demo: paste text, see how likely it is to be AI-written.

* Whole-text score from the fine-tuned ModernBERT + LoRA detector.
* Verdict uses the threshold calibrated on RAID validation human texts at a
  5% false-positive rate (models/detector/calibration.json), so "AI" means
  "scores higher than 95% of human texts I checked".
* Sentence view (texts of 200+ words): each sentence is scored inside a
  passage of about 100 words around it and coloured when the passage scores
  above its own threshold (5% of human passages; src/app/window_calibration.py).
  Shorter passages are not usable: ~80% of 45-word human passages score as AI.
* No verdict under 100 words, for the same reason.
* Input is normalized exactly as in training (``raiddet.detect.textnorm``),
  so layout such as line breaks or curly quotes cannot sway the score.
* Production care: input length limit, request queue with a concurrency
  limit (rate limiting), an in-memory cache, error handling that logs instead
  of crashing, and request logging (hash, length, score, latency) to
  logs/app_requests.jsonl - no raw text is stored.

Run:
    PYTHONPATH=src python -m app.app            # http://127.0.0.1:7860

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from raiddet.detect.textnorm import normalize

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.environ.get("DETECTOR_DIR", ROOT / "models" / "detector"))
LOG = ROOT / "logs" / "app_requests.jsonl"
MAX_CHARS = 20_000
MAX_LEN = 256
MIN_WORDS, VIEW_WORDS, WINDOW_WORDS = 100, 200, 100
# threshold for ~100-word passages: flags 5% of RAID-validation human passages
# (full-precision model, results/final/window_calibration.json, method w100)
WINDOW_THRESHOLD = 0.9294
DEVICE = os.environ.get("APP_DEVICE", "cpu")  # ModernBERT-base is fast enough on CPU


@lru_cache(maxsize=1)
def load():
    cfg = json.loads((MODEL_DIR / "config.json").read_text())
    cal = json.loads((MODEL_DIR / "calibration.json").read_text())
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    base = AutoModelForSequenceClassification.from_pretrained(cfg["model"], num_labels=2)
    if cfg["mode"] == "lora":
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, MODEL_DIR / "model")
    else:
        base.load_state_dict(torch.load(MODEL_DIR / "model" / "weights.pt"), strict=False)
        model = base
    return tok, model.to(DEVICE).eval(), cal


@torch.inference_mode()
def score(texts: list[str]) -> list[float]:
    tok, model, _ = load()
    # normalized as in training, plus lookalike-letter folding (homoglyph defence, textnorm.py)
    texts = [normalize(t, fold=True) for t in texts]
    enc = tok(texts, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(DEVICE)
    return torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().tolist()


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p for p in parts if p.strip()]


def passages(sents: list[str], need: int = WINDOW_WORDS) -> list[str]:
    """A passage of at least `need` words around each sentence (method w100)."""
    out = []
    for i in range(len(sents)):
        lo, hi = i, i + 1
        while sum(len(s.split()) for s in sents[lo:hi]) < need and (lo > 0 or hi < len(sents)):
            lo, hi = max(0, lo - 1), min(len(sents), hi + 1)
        out.append(" ".join(sents[lo:hi]))
    return out


@lru_cache(maxsize=256)
def analyse_cached(text: str) -> tuple:
    _, _, cal = load()
    p = score([text])[0]
    sents = sentences(text) if len(text.split()) >= VIEW_WORDS else []
    s_scores = score(passages(sents)) if sents else []
    return p, cal["threshold"], tuple(zip(sents, s_scores))


def analyse(text: str):
    try:
        return _analyse(text)
    except Exception as e:  # never show a stack trace to the user; log it instead
        LOG.parent.mkdir(exist_ok=True)
        with LOG.open("a") as f:
            f.write(json.dumps({"t": time.time(), "error": repr(e)[:500]}) + "\n")
        return "Something went wrong while scoring this text; please try again.", None, None


def _analyse(text: str):
    t0 = time.time()
    text = (text or "").strip()
    if len(text.split()) < MIN_WORDS:
        return (f"Paste at least {MIN_WORDS} words. On short passages of human writing the detector is "
                "usually wrong (about 4 in 5 human passages of 45 words score as AI), so no verdict is given."), None, None
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]
    p, thr, sent_scores = analyse_cached(text)
    verdict = "Likely AI-generated" if p > thr else "Likely human-written"
    md = (f"### {verdict}\n\nDetector score **{p:.3f}** (AI if above {thr:.3f}, the level "
          f"that flags 5% of human texts in my validation set).\n\n"
          f"*Scores are evidence, not proof: about 1 in 20 human texts like the training data are flagged, and many "
          f"more of other kinds (emails, essays, short posts).*")
    if p > thr and len(text.split()) < VIEW_WORDS:
        md += "\n\n**Weak signal:** cut to 100-150 words, 12-37% of human texts are wrongly called AI (1 in 20 for whole texts)."
    highlights = [(s + " ", "AI-like" if v > WINDOW_THRESHOLD else None) for s, v in sent_scores]
    ms = (time.time() - t0) * 1000
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps({"t": time.time(), "sha1": hashlib.sha1(text.encode()).hexdigest(),
                            "words": len(text.split()), "score": p, "ms": round(ms)}) + "\n")
    return md, {"AI": p, "Human": 1 - p}, highlights


EXAMPLES_FILE = ROOT / "data" / "gen2026" / "demo_examples.json"


def build() -> gr.Blocks:
    examples = json.loads(EXAMPLES_FILE.read_text()) if EXAMPLES_FILE.exists() else []
    with gr.Blocks(title="RAID-2026 AI text detector") as demo:
        gr.Markdown("# Is this text AI-written?\nA detector trained on RAID (2023 models) "
                    "and tested on 2026 models. Paste at least 100 words.")
        with gr.Row():
            inp = gr.Textbox(lines=12, label="Text")
            with gr.Column():
                verdict = gr.Markdown()
                probs = gr.Label(label="Score")
        sent = gr.HighlightedText(label="Sentence view", color_map={"AI-like": "red"})
        gr.Button("Analyse", variant="primary").click(analyse, inp, [verdict, probs, sent])
        if examples:
            gr.Examples([[e["text"]] for e in examples], inp, label="Examples (see source in data/)")
    return demo


if __name__ == "__main__":
    # queue: at most 2 requests are scored at once, at most 20 wait (simple rate limiting)
    build().queue(default_concurrency_limit=2, max_size=20).launch()
