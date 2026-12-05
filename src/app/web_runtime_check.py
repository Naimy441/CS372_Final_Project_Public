"""Check which browser-model files run in the browser's runtime, and match Python.

The browser model uses weight-only 8-bit MatMulNBits nodes (see export_onnx.py).
This runs every candidate file with onnxruntime-web (WebAssembly backend, under
Node): the version transformers.js 3.8.1 bundles, and the latest release. It
compares the logits with Python onnxruntime on the same token ids, and writes
web_runtime_check.json.

Second part ("page"): the page's own scoring code, src/web/worker.js
(normalization, transformers.js tokenizer, onnxruntime-web 1.31), is run under Node on real test texts and its
probabilities are compared with Python (textnorm.normalize(fold=True) +
tokenizer + onnxruntime) on the same texts.

Kaggle job ``webcheck`` (CPU; reads the ``export`` job's web_model/ and candidates/).
AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import glob
import json
import shutil
import subprocess
import sys
from pathlib import Path

ORT_WEB = {"bundled": "1.22.0-dev.20250409-89f8206ba4",  # = @huggingface/transformers 3.8.1
           "latest": "1.31.1"}
W = Path("/kaggle/working/webcheck")
JS = r"""
const ort = require(process.argv[2]);
const fs = require("fs");
ort.env.wasm.numThreads = 1;
(async () => {
  const [, , , model, inputs, out] = process.argv;
  const d = JSON.parse(fs.readFileSync(inputs));
  let sess;
  try {
    sess = await ort.InferenceSession.create(new Uint8Array(fs.readFileSync(model)), { executionProviders: ["wasm"] });
  } catch (e) { console.error("LOAD FAILED:", e && (e.message || e)); process.exit(2); }
  const res = [];
  for (const ex of d) {
    const t = (a) => new ort.Tensor("int64", BigInt64Array.from(a.map(BigInt)), [1, a.length]);
    try {
      const r = await sess.run({ input_ids: t(ex.input_ids), attention_mask: t(ex.attention_mask) });
      res.push(Array.from(r.logits.data));
    } catch (e) { console.error("RUN FAILED:", e && (e.message || e)); process.exit(3); }
  }
  fs.writeFileSync(out, JSON.stringify(res));
  console.log("ok", res.length);
})();
"""


def main() -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime"], check=True)
    import numpy as np
    import onnxruntime as ort
    from transformers import AutoTokenizer

    hits = sorted(glob.glob("/kaggle/input/**/web_model/calibration.json", recursive=True))
    if not hits:
        sys.exit("no web_model/ under /kaggle/input")
    web = Path(hits[0]).parent
    models = sorted(set(web.glob("onnx/*.onnx")) | set(web.parent.glob("candidates/*.onnx")),
                    key=lambda p: p.name)
    W.mkdir(parents=True, exist_ok=True)
    if not shutil.which("node"):
        subprocess.run("apt-get install -y -q nodejs npm > /dev/null", shell=True, check=True)
    for tag, ver in ORT_WEB.items():
        subprocess.run(["npm", "install", "--silent", "--prefix", str(W / tag), f"onnxruntime-web@{ver}"], check=True)
    (W / "run.js").write_text(JS)

    tok = AutoTokenizer.from_pretrained(web)
    texts = ["The committee reviewed the proposal and decided to postpone the vote until next week.",
             "lol idk what ur talking about, that movie was mid at best",
             "In this paper, we propose a novel framework for efficient retrieval. " * 12,
             "Preheat the oven to 350 degrees. Mix flour, sugar and eggs in a bowl.", "Short."]
    exs = [{k: tok(t, truncation=True, max_length=256)[k] for k in ("input_ids", "attention_mask")} for t in texts]
    (W / "inputs.json").write_text(json.dumps(exs))
    report = {"onnxruntime_web": ORT_WEB, "results": []}
    seen = set()
    for m in models:
        if m.name in seen:
            continue
        seen.add(m.name)
        py = np.array([ort.InferenceSession(str(m), providers=["CPUExecutionProvider"]).run(
            None, {k: np.array([v], dtype=np.int64) for k, v in ex.items()})[0][0] for ex in exs])
        for tag in ORT_WEB:
            out = W / f"{m.stem}_{tag}.json"
            r = subprocess.run(["node", str(W / "run.js"), str(W / tag / "node_modules" / "onnxruntime-web"),
                                str(m), str(W / "inputs.json"), str(out)], capture_output=True, text=True)
            row = {"file": m.name, "size_mb": round(m.stat().st_size / 1e6), "ort_web": tag,
                   "ok": r.returncode == 0, "message": (r.stdout + r.stderr).strip()[-300:]}
            if r.returncode == 0:
                row["max_abs_logit_diff_vs_python"] = float(np.abs(np.array(json.loads(out.read_text())) - py).max())
            report["results"].append(row)
            print(json.dumps(row), flush=True)
    report["page"] = page_check(web, ort, np)
    Path("/kaggle/working/web_runtime_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["page"], indent=2), flush=True)


def page_check(web: Path, ort, np) -> dict:
    """Run the page's own scoring code under Node and compare with Python."""
    import os
    import re
    import pandas as pd
    from transformers import AutoTokenizer
    try:
        from textnorm import normalize
    except ImportError:
        from raiddet.detect.textnorm import normalize
    js = Path(os.environ.get("WORKER", str(Path(__file__).parent / "worker.js"))).read_text()
    js = js.replace('"https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1"', '"@huggingface/transformers"')
    js = re.sub(r'"https://cdn.jsdelivr.net/npm/onnxruntime-web@[^"]*"', '"onnxruntime-web"', js)
    js = js.replace("ort.env.wasm.wasmPaths", "// ort.env.wasm.wasmPaths")
    cal = json.loads((web / "calibration.json").read_text())
    js += f"""
import fs from "fs";
const d = JSON.parse(fs.readFileSync("page_inputs.json"));
await setup(await AutoTokenizer.from_pretrained("model"), new Uint8Array(fs.readFileSync("model/{cal['model']}")));
fs.writeFileSync("page_out.json", JSON.stringify(await score(d)));
console.log("page scored", d.length);
"""
    pw = W / "page"
    pw.mkdir(exist_ok=True)
    inst = subprocess.run(["npm", "install", "--ignore-scripts", "--no-audit", "--no-fund", "--prefix", str(pw),
                           "@huggingface/transformers@3.8.1", "onnxruntime-web@" + ORT_WEB["latest"]],
                          capture_output=True, text=True)
    if inst.returncode:
        return {"ok": False, "message": "npm install failed: " + (inst.stdout + inst.stderr)[-800:]}
    (pw / "page.mjs").write_text(js)
    if not (pw / "model").exists():
        (pw / "model").symlink_to(web)
    data = Path(os.environ["DATA_DIR"])
    t = pd.read_parquet(data / "raid_test.parquet")
    g = pd.read_parquet(data / "gen2026_attacked.parquet")
    texts = (t[t["attack"] == "none"].sample(15, random_state=1)["generation"].tolist()
             + t[t["attack"] == "homoglyph"].sample(10, random_state=1)["generation"].tolist()
             + g[g["attack"].isin(["homoglyph", "whitespace", "upper_lower"])].sample(15, random_state=1)["generation"].tolist())
    (pw / "page_inputs.json").write_text(json.dumps(texts))
    r = subprocess.run(["node", "page.mjs"], cwd=pw, capture_output=True, text=True)
    out = {"ok": r.returncode == 0, "message": (r.stdout + r.stderr).strip()[-500:], "n": len(texts)}
    if r.returncode:
        return out
    tok = AutoTokenizer.from_pretrained(web)
    sess = ort.InferenceSession(str(web / cal["model"]), providers=["CPUExecutionProvider"])
    py = []
    for x in texts:
        enc = tok(normalize(x, fold=True), truncation=True, max_length=256, return_tensors="np")
        lg = sess.run(None, {k: enc[k].astype(np.int64) for k in ("input_ids", "attention_mask")})[0][0]
        py.append(1 / (1 + np.exp(lg[0] - lg[1])))
    web_p = np.array(json.loads((pw / "page_out.json").read_text()))
    thr = cal["threshold"]
    out.update(max_abs_prob_diff=float(np.abs(web_p - np.array(py)).max()),
               decision_agreement=float(((web_p > thr) == (np.array(py) > thr)).mean()))
    return out


if __name__ == "__main__":
    main()
