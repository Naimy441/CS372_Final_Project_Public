"""Generate the open-weight part of the 2026 test set on a Colab GPU.

Self-contained (no package imports) so it can be sent to a Colab VM with
``colab exec -s <session> -f src/raiddet/gen/hf_generate.py``. Settings come
from environment variables (``colab exec --env NAME=VALUE``):

    HF_MODEL     Hugging Face model id            (default Qwen/Qwen3.5-4B)
    JOBS         jobs parquet on the VM           (default /content/jobs_2026.parquet)
    OUT          output jsonl on the VM           (default /content/<model>.jsonl)
    BATCH        prompts per generate() call      (default 16)
    LIMIT        only the first N jobs            (default all)

Unlike the API models, open models let me copy RAID's four decoding settings:
greedy or sampling (T=1), each with or without repetition penalty 1.2. Each job
gets one of the four, assigned by a stable hash, so every setting gets ~1/4 of
the jobs.

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DECODINGS = [
    ("greedy", "no"), ("greedy", "yes"), ("sampling", "no"), ("sampling", "yes"),
]
SYSTEM_PROMPT = "You are a helpful assistant."


def decoding_for(job_id: str) -> tuple[str, str]:
    h = int(hashlib.md5(job_id.encode()).hexdigest()[:8], 16)
    return DECODINGS[h % 4]


def load(model_id: str):
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="cuda"
    )
    model.eval()
    return tok, model


def render(tok, prompt: str) -> str:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    # enable_thinking=False turns off <think> blocks on Qwen3.5 / SmolLM3; other
    # chat templates ignore the extra variable.
    return tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


@torch.inference_mode()
def generate_batch(tok, model, jobs: list[dict], decoding: str, rep: str) -> list[str]:
    texts = [render(tok, j["prompt"]) for j in jobs]
    enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
    max_new = int(min(1024, max(j["target_words"] for j in jobs) * 1.7 + 64))
    kwargs = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id,
                  repetition_penalty=1.2 if rep == "yes" else 1.0)
    if decoding == "sampling":
        kwargs.update(do_sample=True, temperature=1.0, top_p=1.0, top_k=0)
    else:
        kwargs.update(do_sample=False)
    out = model.generate(**enc, **kwargs)
    new = out[:, enc["input_ids"].shape[1]:]
    return tok.batch_decode(new, skip_special_tokens=True)


def main() -> None:
    model_id = os.environ.get("HF_MODEL", "Qwen/Qwen3.5-4B")
    jobs_path = os.environ.get("JOBS", "/content/jobs_2026.parquet")
    short = model_id.split("/")[-1]
    out_path = Path(os.environ.get("OUT", f"/content/{short}.jsonl"))
    batch = int(os.environ.get("BATCH", "16"))
    limit = os.environ.get("LIMIT")

    jobs = pd.read_parquet(jobs_path)
    if limit:
        jobs = jobs.head(int(limit))
    done = set()
    if out_path.exists():
        done = {json.loads(l)["job_id"] for l in out_path.open() if l.strip()}
    jobs = jobs[~jobs["job_id"].isin(done)].copy()
    jobs[["decoding", "repetition_penalty"]] = [decoding_for(j) for j in jobs["job_id"]]
    # batch similar lengths together to waste less padding
    jobs = jobs.sort_values(["decoding", "repetition_penalty", "target_words"])
    print(f"{model_id}: {len(jobs)} jobs to do, {len(done)} done", flush=True)

    tok, model = load(model_id)
    t0, n = time.time(), 0
    with out_path.open("a") as f:
        for (dec, rep), grp in jobs.groupby(["decoding", "repetition_penalty"]):
            recs = grp.to_dict("records")
            for i in range(0, len(recs), batch):
                chunk = recs[i:i + batch]
                tb = time.time()
                outs = generate_batch(tok, model, chunk, dec, rep)
                dt = time.time() - tb
                for job, text in zip(chunk, outs):
                    f.write(json.dumps({
                        **job, "text": text, "model": short, "served_model": model_id,
                        "latency_s": round(dt / len(chunk), 2), "error": None,
                    }) + "\n")
                f.flush()
                n += len(chunk)
                print(f"{short} {dec}/{rep}: {n}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"done {n} in {time.time() - t0:.0f}s -> {out_path}")


if __name__ == "__main__":
    main()
