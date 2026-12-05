"""Can the detector score parts of a text? Calibrate the demo's sentence view.

The demos also score each sentence together with its neighbours, to show where a
mixed text changes hands. Testing the browser demo showed that short windows of a
*human* text all scored near 1.0 while the whole text scored 0.01: the detector
was trained on whole documents (about 100-300 words), and short snippets are out
of distribution. This measures, on held-out texts, how well windows of different
sizes separate human from AI text, and the threshold that flags 5% of human
windows for each size, using the browser model (same scores as the page).

Windows (built the way the page builds them, from its sentence splitter):
  n1    the sentence and one neighbour on each side (what the demo first did)
  n2    two neighbours on each side
  w60   neighbours added symmetrically until the window has at least 60 words
  w100  ... at least 100 words

Kaggle job ``windows`` (reads the ``export`` job's output). On a GPU it scores with
the merged full-precision model (the browser model's decisions agree with it on
99.5-99.9% of texts); on CPU with the browser's 8-bit ONNX model.
Writes /kaggle/working/window_calibration.json.
AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
METHODS = ["n1", "n2", "w60", "w100"]


def windows(text: str, method: str) -> list[str]:
    sents = [s for s in SPLIT.split(text.strip()) if s.strip()]
    out = []
    for i in range(len(sents)):
        if method in ("n1", "n2"):
            k = int(method[1])
            lo, hi = max(0, i - k), i + k + 1
        else:
            need, lo, hi = int(method[1:]), i, i + 1
            while sum(len(s.split()) for s in sents[lo:hi]) < need and (lo > 0 or hi < len(sents)):
                lo, hi = max(0, lo - 1), min(len(sents), hi + 1)
        out.append(" ".join(sents[lo:hi]))
    return out


def main() -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime"], check=True)
    import numpy as np
    import onnxruntime as ort
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from transformers import AutoTokenizer
    try:
        from textnorm import normalize
    except ImportError:
        from raiddet.detect.textnorm import normalize

    import torch
    web = Path(sorted(glob.glob("/kaggle/input/**/web_model/calibration.json", recursive=True))[0]).parent
    cal = json.loads((web / "calibration.json").read_text())
    tok = AutoTokenizer.from_pretrained(web)
    gpu = torch.cuda.is_available()
    if gpu:
        from transformers import AutoModelForSequenceClassification
        merged = Path(sorted(glob.glob("/kaggle/input/**/merged_model/config.json", recursive=True))[0]).parent
        model = AutoModelForSequenceClassification.from_pretrained(merged).cuda().eval().half()
    else:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = os.cpu_count() or 4
        sess = ort.InferenceSession(str(web / cal["model"]), opts, providers=["CPUExecutionProvider"])

    def score(texts: list[str]) -> np.ndarray:
        out = np.zeros(len(texts))
        order = np.argsort([len(t) for t in texts])
        for s in range(0, len(texts), 32):
            idx = order[s:s + 32]
            batch = [normalize(texts[i], fold=True) for i in idx]
            if gpu:
                enc = tok(batch, truncation=True, max_length=256, padding=True, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    lg = model(**enc).logits.float().cpu().numpy()
            else:
                enc = tok(batch, truncation=True, max_length=256, padding=True, return_tensors="np")
                lg = sess.run(None, {k: enc[k].astype(np.int64) for k in ("input_ids", "attention_mask")})[0]
            out[idx] = 1 / (1 + np.exp(lg[:, 0] - lg[:, 1]))
        return out

    data = Path(os.environ["DATA_DIR"])
    val = pd.read_parquet(data / "raid_val.parquet")
    val = val[(val["attack"] == "none") & (val["generation"].str.split().str.len() >= 80)]
    gen = pd.read_parquet(data / "gen2026_test.parquet")
    gen = gen[gen["generation"].str.split().str.len() >= 80]
    texts = pd.concat([val[val["label"] == 0].sample(200, random_state=0).assign(src="val human"),
                       val[val["label"] == 1].sample(200, random_state=0).assign(src="val AI"),
                       gen.sample(200, random_state=0).assign(src="2026 AI", label=1)])
    rng = np.random.default_rng(0)
    rows = []
    for m in METHODS:
        for t in texts.itertuples():
            w = windows(t.generation, m)
            for j in rng.choice(len(w), size=min(3, len(w)), replace=False):  # 3 windows per text
                rows.append({"method": m, "src": t.src, "label": t.label, "text": w[j], "words": len(w[j].split())})
    win = pd.DataFrame(rows)
    t0 = time.time()
    win["score"] = score(win["text"].tolist())
    print(f"scored {len(win)} windows in {time.time() - t0:.0f}s", flush=True)
    full = score(texts["generation"].tolist())

    report = {"model": "merged fp32 (GPU, fp16 inference)" if gpu else cal["model"], "n_texts": len(texts), "whole_text": {}, "methods": {}}
    h = texts["label"].to_numpy() == 0
    thr_full = float(np.quantile(full[h], 0.95, method="higher"))
    report["whole_text"] = {"auroc": float(roc_auc_score(texts["label"], full)), "threshold": thr_full,
                            "tpr_val_ai": float((full[texts["src"].to_numpy() == "val AI"] > thr_full).mean()),
                            "tpr_2026_ai": float((full[texts["src"].to_numpy() == "2026 AI"] > thr_full).mean()),
                            "median_human_score": float(np.median(full[h]))}
    for m, g in win.groupby("method"):
        hum = g[g["label"] == 0]["score"]
        thr = float(np.quantile(hum, 0.95, method="higher"))
        report["methods"][m] = {
            "n_windows": len(g), "median_words": float(g["words"].median()),
            "auroc": float(roc_auc_score(g["label"], g["score"])),
            "median_human_score": float(hum.median()),
            "human_flagged_at_whole_text_threshold": float((hum > thr_full).mean()),
            "threshold_5pct_fpr": thr,
            "tpr_val_ai": float((g[g["src"] == "val AI"]["score"] > thr).mean()),
            "tpr_2026_ai": float((g[g["src"] == "2026 AI"]["score"] > thr).mean()),
        }
    Path("/kaggle/working/window_calibration.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
