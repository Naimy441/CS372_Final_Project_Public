"""How often does the detector call *human* writing AI outside RAID's test set?

Prompted by a demo user pasting a short note they wrote themselves (65 words) and
getting a score of 1.000. RAID's human texts are long documents from eight
domains (news, Wikipedia, abstracts, recipes, Reddit, reviews, poetry, books),
and the headline 5% FPR is measured on exactly those. This job measures:

A. Length. The first N words of held-out RAID validation texts (human and AI),
   N in 25, 50, 75, 100, 150 and whole, scored at the 5%-FPR threshold set on
   whole validation human texts (the demo's rule). Shows whether short text alone
   is flagged.
B. Other human writing. Samples from public human-written corpora that are not
   in RAID (emails, Yelp reviews, WritingPrompts stories, student essays,
   tweets, Reddit posts), each scored whole, with the FPR by length bucket.

Uses the merged full-precision model from the ``export`` job (the browser
model's decisions agree with it on 99.5-99.9% of texts). Runs on CPU (GPU if present).
Kaggle job ``humanfpr``; writes /kaggle/working/human_fpr.json and human_fpr_scores.parquet.
AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import glob
import json
import os
import time
from pathlib import Path

LENGTHS = [25, 50, 75, 100, 150, 0]   # 0 = whole text
N_PER = 300
# (name, hub id, config, split, column or None = longest string column)
CORPORA = [
    ("emails (Enron, AESLC)", "Yale-LILY/aeslc", None, "train", "email_body"),
    ("Yelp reviews", "Yelp/yelp_review_full", None, "train", "text"),
    ("WritingPrompts stories", "euclaise/writingprompts", None, "train", "story"),
    ("student essays (IvyPanda)", "qwedsacf/ivypanda-essays", None, "train", None),
    ("tweets", "cardiffnlp/tweet_eval", "sentiment", "train", "text"),
    ("Reddit posts", "sentence-transformers/reddit-title-body", None, "train", "body"),
]


def first_words(t: str, n: int) -> str:
    return t if n == 0 else " ".join(t.split()[:n])


def main() -> None:
    import numpy as np
    import pandas as pd
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    try:
        from textnorm import normalize
    except ImportError:
        from raiddet.detect.textnorm import normalize

    merged = Path(sorted(glob.glob("/kaggle/input/**/merged_model/config.json", recursive=True))[0]).parent
    base = (merged / "base_model.txt").read_text().strip()
    tok = AutoTokenizer.from_pretrained(base)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(os.cpu_count() or 4)
    model = AutoModelForSequenceClassification.from_pretrained(merged).to(dev).eval()
    if dev == "cuda":
        model = model.half()

    @torch.no_grad()
    def score(texts: list[str]) -> np.ndarray:
        out = np.zeros(len(texts))
        order = np.argsort([len(t) for t in texts])
        for s in range(0, len(texts), 32):
            idx = order[s:s + 32]
            enc = tok([normalize(texts[i], fold=True) for i in idx], truncation=True, max_length=256,
                      padding=True, return_tensors="pt").to(dev)
            out[idx] = torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy()
        return out

    data = Path(os.environ["DATA_DIR"])
    val = pd.read_parquet(data / "raid_val.parquet")
    val = val[val["attack"] == "none"]
    hum_all = val[val["label"] == 0]
    if len(hum_all) > 3000:
        hum_all = hum_all.sample(3000, random_state=1)
    thr = float(np.quantile(score(hum_all["generation"].tolist()), 0.95, method="higher"))
    print(f"threshold (5% FPR on {len(hum_all)} whole val human texts): {thr:.4f}", flush=True)
    rep = {"threshold": thr, "n_threshold_humans": len(hum_all), "length": [], "corpora": []}
    rows = []

    # ---- A. prefixes of held-out RAID texts
    long = val[val["generation"].str.split().str.len() >= 160]
    for lab in (0, 1):
        g = long[long["label"] == lab].sample(N_PER, random_state=0)
        for n in LENGTHS:
            s = score([first_words(t, n) for t in g["generation"]])
            rep["length"].append({"label": "human" if lab == 0 else "AI", "first_words": n or "whole",
                                  "flagged_as_AI": float((s > thr).mean()), "median_score": float(np.median(s))})
            rows += [{"set": f"RAID val {'human' if lab == 0 else 'AI'}", "first_words": n, "domain": d,
                      "score": x} for d, x in zip(g["domain"], s)]
    # by domain at 50 words, humans
    print(pd.DataFrame(rep["length"]).to_string(), flush=True)

    # ---- B. other human corpora
    for name, hub, cfg, split, col in CORPORA:
        try:
            t0 = time.time()
            ds = load_dataset(hub, cfg, split=split, streaming=True)
            texts = []
            for ex in ds.shuffle(seed=0, buffer_size=5000):
                c = col or max((k for k, v in ex.items() if isinstance(v, str)), key=lambda k: len(ex[k]))
                t = (ex.get(c) or "").strip()
                if len(t.split()) >= 15:
                    texts.append(t)
                if len(texts) >= N_PER:
                    break
            s = score(texts)
            w = np.array([len(t.split()) for t in texts])
            buckets = {}
            for lo, hi in [(15, 50), (50, 100), (100, 200), (200, 10**9)]:
                m = (w >= lo) & (w < hi)
                if m.sum() >= 10:
                    buckets[f"{lo}-{hi if hi < 10**9 else ''}"] = {"n": int(m.sum()), "flagged_as_AI": float((s[m] > thr).mean())}
            rep["corpora"].append({"corpus": name, "hub": hub, "n": len(texts), "median_words": float(np.median(w)),
                                   "flagged_as_AI": float((s > thr).mean()), "median_score": float(np.median(s)),
                                   "by_length": buckets})
            rows += [{"set": name, "first_words": 0, "domain": "", "score": x, "words": int(n)} for x, n in zip(s, w)]
            print(f"{name}: n={len(texts)} flagged {(s > thr).mean():.3f} ({time.time() - t0:.0f}s) {buckets}", flush=True)
        except Exception as e:  # a corpus that fails to load is reported, not fatal
            rep["corpora"].append({"corpus": name, "hub": hub, "error": repr(e)[:300]})
            print(f"{name}: FAILED {e!r}"[:400], flush=True)

    Path("/kaggle/working/human_fpr.json").write_text(json.dumps(rep, indent=2))
    pd.DataFrame(rows).to_parquet("/kaggle/working/human_fpr_scores.parquet")
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
