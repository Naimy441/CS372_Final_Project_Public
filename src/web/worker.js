// Scoring worker for the in-browser demo (src/web/index.html).
//
// Runs off the page's main thread so the page stays responsive while the model
// downloads and while it scores (WebAssembly inference on a long text takes a few
// seconds). Same steps as the full-precision Gradio app (src/app/app.py):
// normalize text (raiddet.detect.textnorm), tokenize to 256 tokens, run the
// detector, softmax. The model runs on ONNX Runtime Web 1.31 because the
// weight-only 8-bit operator (MatMulNBits, 8 bits) fails to load in the 1.22 build
// that transformers.js 3.8.1 bundles; transformers.js only tokenizes. Checked
// against Python end to end by src/app/web_runtime_check.py.
//
// Messages in:  {type: "init"} | {type: "score", id, texts}
// Messages out: {type: "download", got, total} | {type: "ready", cal}
//               {type: "progress", id, done, total} | {type: "result", id, scores}
//               {type: "error", id?, message}
// AI-assisted: written with Claude Code (see ATTRIBUTION.md).

import { AutoTokenizer, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
env.allowRemoteModels = false;   // everything is served by this Space
env.allowLocalModels = true;
env.localModelPath = "./";

const MAX_LEN = 256, BATCH = 2;  // small batches so the page can show progress
let tok, session, cal;

// --- same as raiddet.detect.textnorm.normalize(text, fold=True) -------------------
const QUOTES = { "“": '"', "”": '"', "„": '"', "‘": "'", "’": "'", "‚": "'",
                 "—": "-", "–": "-", "−": "-", "…": "..." };
// lookalike Cyrillic/Greek letters -> Latin, only inside Latin-script text
const CONFUSABLES = { "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j",
  "ѕ": "s", "ԁ": "d", "һ": "h", "ԛ": "q", "ԝ": "w", "ӏ": "l", "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M",
  "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X", "І": "I", "Ј": "J", "Ѕ": "S", "Ү": "Y", "Ԝ": "W",
  "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P",
  "Τ": "T", "Υ": "Y", "Χ": "X", "ο": "o" };
const isLetter = (c) => /\p{L}/u.test(c);
const latinLike = (c) => c.charCodeAt(0) < 128 || c in CONFUSABLES || !isLetter(c);
function foldConfusables(t) {
  const letters = [...t].filter(isLetter);
  const latin = letters.filter((c) => c.charCodeAt(0) < 128 || c in CONFUSABLES).length;
  if (!letters.length || latin < 0.9 * letters.length) return t;
  return t.replace(/[\p{L}\p{N}_]+/gu, (w) => [...w].every(latinLike) ? [...w].map((c) => CONFUSABLES[c] ?? c).join("") : w);
}
export function normalize(t) {
  return foldConfusables(t.replace(/[​‌‍⁠﻿]/g, "")
          .replace(/[“”„‘’‚—–−…]/g, (c) => QUOTES[c])
          .replace(/[\s\x1c-\x1f\x85]+/g, " ").trim());  // = Python \s
}

// transformers.js 3.8.1 truncates ModernBERT input to [CLS] + 255 tokens with no closing [SEP];
// the Python tokenizer (used in training) keeps [CLS] + 254 tokens + [SEP]. Put the [SEP] back.
function fixTruncation(enc) {
  const [B, L] = enc.input_ids.dims, ids = enc.input_ids.data, mask = enc.attention_mask.data;
  const sep = BigInt(tok.sep_token_id);
  for (let j = 0; j < B; j++) {
    let n = 0;
    for (let k = 0; k < L; k++) n += Number(mask[j * L + k]);
    if (n === MAX_LEN && ids[j * L + n - 1] !== sep) ids[j * L + n - 1] = sep;
  }
}

export async function setup(tokenizer, modelBytes) {
  tok = tokenizer;
  session = await ort.InferenceSession.create(modelBytes, { executionProviders: ["wasm"] });
}

// probability of "AI" for each text (softmax of the two logits, class 1 = AI)
export async function score(texts, onProgress = () => {}) {
  const out = [];
  for (let i = 0; i < texts.length; i += BATCH) {
    const batch = texts.slice(i, i + BATCH).map(normalize);
    const enc = tok(batch, { padding: true, truncation: true, max_length: MAX_LEN });
    fixTruncation(enc);
    const feeds = {};
    for (const k of ["input_ids", "attention_mask"]) feeds[k] = new ort.Tensor("int64", enc[k].data, enc[k].dims);
    const logits = (await session.run(feeds)).logits.data;
    for (let j = 0; j < batch.length; j++) out.push(1 / (1 + Math.exp(logits[2 * j] - logits[2 * j + 1])));
    onProgress(Math.min(i + BATCH, texts.length), texts.length);
  }
  return out;
}

async function download(url, onProgress, expected = 0) {  // the ONNX file, with progress (the browser caches it)
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  const total = +r.headers.get("content-length") || expected, reader = r.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    onProgress(got, total);
  }
  const buf = new Uint8Array(got);
  let o = 0;
  for (const p of parts) { buf.set(p, o); o += p.length; }
  return buf;
}

if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
  self.onmessage = async ({ data }) => {
    try {
      if (data.type === "init") {
        cal = await fetch("model/calibration.json").then((r) => r.json());  // threshold + which ONNX file
        let last = 0;
        const [t, bytes] = await Promise.all([
          AutoTokenizer.from_pretrained("model"),
          download("model/" + cal.model, (got, total) => {
            if (got - last > 1e6 || got === total) { last = got; self.postMessage({ type: "download", got, total }); }
          }, cal.bytes || 0),
        ]);
        self.postMessage({ type: "download", got: 1, total: 1, preparing: true });
        await setup(t, bytes);
        self.postMessage({ type: "ready", cal });
      } else if (data.type === "score") {
        const scores = await score(data.texts, (done, total) =>
          self.postMessage({ type: "progress", id: data.id, done, total }));
        self.postMessage({ type: "result", id: data.id, scores });
      }
    } catch (e) {
      self.postMessage({ type: "error", id: data.id, message: String(e && (e.message || e)) });
    }
  };
}
