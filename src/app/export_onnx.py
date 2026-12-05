"""Export the trained detector for the in-browser demo, and measure what it costs.

The free Hugging Face Space tier only serves static files, so the web demo runs
the model in the visitor's browser with ONNX Runtime Web (transformers.js tokenizes).
That needs (1) the LoRA adapter merged into ModernBERT, (2) an ONNX graph, and
(3) smaller weights than the ~600 MB fp32 graph. Quantization changes the
scores, so ``variants`` builds several quantized candidates and scores each
against the PyTorch scores written during training, and ``check`` re-scores
validation, RAID-test and RAID-2026 texts with the chosen one:

* agreement of AI/human decisions, mean |prob difference|, rank correlation
* TPR at 5% FPR for both models, each with its own threshold from val humans
* a new threshold for the browser model (web/calibration.json), so the demo
  still flags 5% of validation human texts

The full-precision Gradio app (src/app/app.py) stays the reference demo.

    python export_onnx.py merge    # PEFT adapter -> merged HF model   (training env)
    python export_onnx.py export   # merged -> ONNX fp32               (pins transformers 4.x)
    python export_onnx.py variants # quantized candidates, pick the most faithful
    python export_onnx.py check    # chosen model vs PyTorch, calibration

Runs as the Kaggle job ``export`` (src/kaggle/kjob.py), CPU only. Env:
RUN_DIR (trained run; default: found under /kaggle/input), DATA_DIR, OUT_DIR.
AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working/web_model"))
MERGED = OUT.parent / "merged_model"
MAX_LEN = 256
# ModernBERT traces cleanly with the TorchScript exporter under transformers 4.48-4.51
# (later versions build attention masks in ways the tracer can't follow)
PINS = ["transformers>=4.48,<4.52", "onnx", "onnxruntime", "onnxscript"]


def run_dir() -> Path:
    if os.environ.get("RUN_DIR"):
        return Path(os.environ["RUN_DIR"])
    hits = sorted(glob.glob("/kaggle/input/**/main_r16/config.json", recursive=True))
    if not hits:
        sys.exit("no trained run found (main_r16/config.json) under /kaggle/input")
    return Path(hits[0]).parent


def merge() -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    run = run_dir()
    cfg = json.loads((run / "config.json").read_text())
    print("run:", run, "| base:", cfg["model"], "| mode:", cfg["mode"], flush=True)
    base = AutoModelForSequenceClassification.from_pretrained(cfg["model"], num_labels=2,
                                                              torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(base, run / "model").merge_and_unload()
    model.config.id2label = {0: "human", 1: "ai"}
    model.config.label2id = {"human": 0, "ai": 1}
    model.save_pretrained(MERGED, safe_serialization=True)
    AutoTokenizer.from_pretrained(cfg["model"]).save_pretrained(MERGED)
    (MERGED / "base_model.txt").write_text(cfg["model"])  # tokenizer source for the 4.x export step
    print("merged ->", MERGED, flush=True)


def export() -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PINS], check=True)
    import numpy as np
    import onnxruntime as ort
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model = AutoModelForSequenceClassification.from_pretrained(MERGED, attn_implementation="eager").eval()
    # the tokenizer files saved by transformers 5 name a class 4.x doesn't have: reload from the hub
    tok = AutoTokenizer.from_pretrained((MERGED / "base_model.txt").read_text().strip())

    class Logits(torch.nn.Module):  # plain tensor in, plain tensor out
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    (OUT / "onnx").mkdir(parents=True, exist_ok=True)
    fp32 = OUT / "onnx" / "model.onnx"
    dummy = tok(["a short text", "a somewhat longer text " * 30], padding=True, return_tensors="pt")
    torch.onnx.export(Logits(model), (dummy["input_ids"], dummy["attention_mask"]), str(fp32),
                      input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                                    "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    # the graph must match PyTorch on lengths and batch sizes it was not traced with
    probe = tok(["Short one.", "Medium length sentence that keeps going for a while. " * 4,
                 "Long text that will be truncated. " * 80], truncation=True, max_length=MAX_LEN,
                padding=True, return_tensors="pt")
    with torch.no_grad():
        ref = model(**probe).logits.numpy()
    got = ort.InferenceSession(str(fp32)).run(None, {k: probe[k].numpy() for k in ("input_ids", "attention_mask")})[0]
    err = float(np.abs(ref - got).max())
    print(f"onnx fp32 vs pytorch: max |logit diff| = {err:.2e}", flush=True)
    if err > 1e-3:
        sys.exit("ONNX graph does not match PyTorch")
    model.config.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    for f in sorted((OUT / "onnx").iterdir()):
        print(f"{f.name}: {f.stat().st_size / 1e6:.0f} MB", flush=True)


# ------------------------------------------------------------ quantization
# Attempt 1 used dynamic int8 (weights AND activations quantized): it agreed with
# PyTorch on only 89% of validation decisions and lost 12 points of TPR, because
# ModernBERT's GeGLU activations have large outliers. These candidates are scored
# against PyTorch on a sample; the most faithful one becomes the browser model.
# file names follow transformers.js's dtype convention (onnx/model_<suffix>.onnx)
CANDIDATES = {"q8_dynamic": ("model_quantized.onnx", "q8"),          # per-channel dynamic int8
              "w8": ("model_int8.onnx", "int8"),                    # weight-only 8-bit (MatMulNBits)
              "w4": ("model_q4.onnx", "q4")}                        # weight-only 4-bit (MatMulNBits)


def nbits(src: Path, dst: Path, bits: int) -> None:
    import onnx
    try:
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer as Q
    except ImportError:
        from onnxruntime.quantization.matmul_4bits_quantizer import MatMul4BitsQuantizer as Q
    kw = {"bits": bits} if "bits" in Q.__init__.__code__.co_varnames else {}
    q = Q(onnx.load(str(src)), block_size=32, is_symmetric=True, **kw)
    q.process()
    q.model.save_model_to_file(str(dst), use_external_data_format=False)


def build_candidates() -> dict[str, Path]:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    src, d = OUT / "onnx" / "model.onnx", OUT.parent / "candidates"
    d.mkdir(exist_ok=True)
    built = {}
    for name, (fname, _) in CANDIDATES.items():
        dst = d / fname
        try:
            if name == "q8_dynamic":
                quantize_dynamic(src, dst, weight_type=QuantType.QInt8, per_channel=True)
            else:
                nbits(src, dst, 8 if name == "w8" else 4)
            built[name] = dst
            print(f"built {name}: {dst.stat().st_size / 1e6:.0f} MB", flush=True)
        except Exception as e:  # noqa: BLE001 - a candidate the installed ORT can't build is skipped
            print(f"skip {name}: {type(e).__name__}: {e}", flush=True)
    return built


def variants() -> None:
    import shutil
    import numpy as np
    built = build_candidates()
    val = joined_sets()["val"]
    sample = pd_concat([val[val["label"] == 0].sample(1000, random_state=0),
                        val[val["label"] == 1].sample(500, random_state=0)])
    gen = joined_sets()["gen2026"].sample(600, random_state=0)
    rows = []
    for name, path in built.items():
        t0 = time.time()
        sess = session(path)
        sv, sg = score(sample["generation"].tolist(), sess), score(gen["generation"].tolist(), sess)
        h = sample["label"] == 0
        thr_p = float(np.quantile(sample.loc[h, "score"], 0.95, method="higher"))
        thr_w = float(np.quantile(sv[h.to_numpy()], 0.95, method="higher"))
        rows.append({"candidate": name, "file": path.name, "size_mb": round(path.stat().st_size / 1e6),
                     "val_agreement": float(((sample["score"] > thr_p).to_numpy() == (sv > thr_w)).mean()),
                     "val_mean_abs_diff": float(np.abs(sample["score"].to_numpy() - sv).mean()),
                     "gen2026_agreement": float(((gen["score"] > thr_p).to_numpy() == (sg > thr_w)).mean()),
                     "gen2026_tpr_pytorch": float((gen["score"] > thr_p).mean()),
                     "gen2026_tpr_candidate": float((sg > thr_w).mean()),
                     "texts_per_s": round((len(sample) + len(gen)) / (time.time() - t0), 1)})
        print(json.dumps(rows[-1]), flush=True)
    # most faithful; a smaller file wins if it is within half a point
    rows.sort(key=lambda r: -r["val_agreement"])
    best = rows[0]
    for r in sorted(rows, key=lambda r: r["size_mb"]):
        if r["val_agreement"] >= best["val_agreement"] - 0.005:
            best = r
            break
    shutil.copy(built[best["candidate"]], OUT / "onnx" / best["file"])
    choice = {"candidate": best["candidate"], "file": best["file"], "dtype": CANDIDATES[best["candidate"]][1]}
    (OUT.parent / "web_choice.json").write_text(json.dumps(choice))
    (OUT.parent / "web_variants.json").write_text(json.dumps({"rows": rows, "choice": choice}, indent=2))
    print("chosen:", choice, flush=True)


def pd_concat(dfs):
    import pandas as pd
    return pd.concat(dfs)


def session(path: Path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = os.cpu_count() or 4
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def score(texts: list[str], sess):
    import numpy as np
    from transformers import AutoTokenizer
    try:
        from textnorm import normalize
    except ImportError:
        from raiddet.detect.textnorm import normalize
    tok = AutoTokenizer.from_pretrained(OUT)
    out = []
    order = np.argsort([len(t) for t in texts])
    for s in range(0, len(texts), 32):
        idx = order[s:s + 32]
        enc = tok([normalize(texts[i]) for i in idx], truncation=True, max_length=MAX_LEN,
                  padding=True, return_tensors="np")
        logits = sess.run(None, {k: enc[k].astype(np.int64) for k in ("input_ids", "attention_mask")})[0]
        e = np.exp(logits - logits.max(1, keepdims=True))
        out.append(np.stack([idx, (e / e.sum(1, keepdims=True))[:, 1]], 1))
    o = np.concatenate(out)
    return o[np.argsort(o[:, 0]), 1]


def joined_sets(val_ai: int | None = None) -> dict:
    """PyTorch scores from training joined with their texts."""
    import pandas as pd
    run, data = run_dir(), Path(os.environ["DATA_DIR"])

    def joined(scores_file: str, data_file: str, n: int | None, only_clean: bool = False) -> pd.DataFrame:
        ref = pd.read_parquet(run / scores_file).drop_duplicates("id")
        txt = pd.read_parquet(data / data_file, columns=["id", "generation"]).drop_duplicates("id")
        df = ref.merge(txt, on="id")
        if only_clean and "attack" in df:
            df = df[df["attack"] == "none"]
        return df.sample(min(n, len(df)), random_state=0) if n else df

    val = joined("scores_val.parquet", "raid_val.parquet", None)
    if val_ai:  # every human (they set the threshold), a sample of AI texts
        val = pd.concat([val[val["label"] == 0], val[val["label"] == 1].sample(val_ai, random_state=0)])
    return {"val": val,
            "raid_test_clean": joined("scores_test.parquet", "raid_test.parquet", 3000, only_clean=True),
            "gen2026": joined("scores_gen2026.parquet", "gen2026.parquet", None)}


def check() -> None:
    """Full comparison of the chosen browser model with PyTorch; writes its calibration."""
    import numpy as np
    from scipy.stats import spearmanr

    choice = json.loads((OUT.parent / "web_choice.json").read_text())
    web, fp32 = session(OUT / "onnx" / choice["file"]), session(OUT / "onnx" / "model.onnx")
    sets = joined_sets(val_ai=3000)
    t0 = time.time()
    for name, df in sets.items():
        df["web"] = score(df["generation"].tolist(), web)
        print(f"scored {name}: {len(df)} texts, {time.time() - t0:.0f}s", flush=True)
    fid = sets["raid_test_clean"].head(300).copy()
    fid["fp32_onnx"] = score(fid["generation"].tolist(), fp32)

    val_h = sets["val"].query("label == 0")
    thr = {"pytorch": float(np.quantile(val_h["score"], 0.95, method="higher")),
           "web": float(np.quantile(val_h["web"], 0.95, method="higher"))}
    rows = []
    for name, df in sets.items():
        ai, hu = df[df["label"] == 1], df[df["label"] == 0]
        rows.append({
            "set": name, "n": len(df),
            "decision_agreement": float(((df["score"] > thr["pytorch"]) == (df["web"] > thr["web"])).mean()),
            "mean_abs_prob_diff": float((df["score"] - df["web"]).abs().mean()),
            "spearman": float(spearmanr(df["score"], df["web"]).statistic),
            "tpr_pytorch": float((ai["score"] > thr["pytorch"]).mean()) if len(ai) else None,
            "tpr_web": float((ai["web"] > thr["web"]).mean()) if len(ai) else None,
            "fpr_pytorch": float((hu["score"] > thr["pytorch"]).mean()) if len(hu) else None,
            "fpr_web": float((hu["web"] > thr["web"]).mean()) if len(hu) else None,
        })
    report = {"model": choice, "thresholds": thr, "sets": rows,
              "onnx_fp32_vs_pytorch_mean_abs_diff": float((fid["score"] - fid["fp32_onnx"]).abs().mean()),
              "size_mb": {f.name: round(f.stat().st_size / 1e6) for f in (OUT / "onnx").iterdir()}}
    (OUT.parent / "web_model_check.json").write_text(json.dumps(report, indent=2))
    (OUT / "calibration.json").write_text(json.dumps(
        {"threshold": thr["web"], "target_fpr": 0.05, "dtype": choice["dtype"],
         "model": "onnx/" + choice["file"], "source": "browser-model scores of RAID validation human texts",
         "n_val_human": len(val_h)}, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    (OUT / "onnx" / "model.onnx").unlink()  # the fp32 graph (~600 MB) is not served


if __name__ == "__main__":
    {"merge": merge, "export": export, "variants": variants, "check": check}[sys.argv[1]]()
