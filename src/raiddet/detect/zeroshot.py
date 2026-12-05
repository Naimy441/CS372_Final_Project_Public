"""Zero-shot detectors: perplexity and Binoculars.

* Perplexity: AI text is usually more predictable to a language model, so a
  low log-perplexity suggests AI.
* Binoculars (Hans et al., ICML 2024): divide the observer model's
  log-perplexity by the cross-perplexity between an observer and a performer
  model that share a tokenizer. This corrects for prompts that make any text
  look surprising. Low score -> AI.

The paper uses Falcon-7B / Falcon-7B-instruct; both together don't fit a 16 GB
T4, so I use the Qwen2.5-1.5B base / instruct pair (an older model generation
than my Qwen3.5 generator; the bias this could add is noted in the README).

Self-contained so it can run on a Colab VM via ``colab exec -f``. Env vars:
    INPUT   parquet with columns id, generation   (default /content/score_in.parquet)
    OUTPUT  parquet with id, ppl, x_ppl, binoculars (default /content/score_out.parquet)
    OBSERVER / PERFORMER  model ids; BATCH (default 4); MAX_TOKENS (default 512)

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import os
import time

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

try:  # same folder on Kaggle/Colab; package import when run with -m locally
    from textnorm import maybe_normalize
except ImportError:
    from raiddet.detect.textnorm import maybe_normalize

OBSERVER = os.environ.get("OBSERVER", "Qwen/Qwen2.5-1.5B")
PERFORMER = os.environ.get("PERFORMER", "Qwen/Qwen2.5-1.5B-Instruct")


def load(model_id: str):
    return AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="cuda"
    ).eval()


@torch.inference_mode()
def score_batch(tok, observer, performer, texts: list[str], max_tokens: int) -> dict:
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
              max_length=max_tokens).to("cuda")
    ids, mask = enc["input_ids"], enc["attention_mask"]
    targets, tmask = ids[:, 1:], mask[:, 1:].float()
    # Qwen's vocabulary is 152k, so full fp32 logits are ~0.3 GB per sequence;
    # keep fp16 outputs and upcast one tensor at a time (OOM'd at batch 16).
    obs_logits = observer(**enc).logits[:, :-1]
    perf_logits = performer(**enc).logits[:, :-1]

    # log-perplexity of the text under the observer
    logp_obs = F.log_softmax(obs_logits.float(), dim=-1)
    del obs_logits
    nll = -logp_obs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    ppl = (nll * tmask).sum(1) / tmask.sum(1)

    # cross-perplexity: observer's expected loss under performer's next-token dist.
    p_perf = F.softmax(perf_logits.float(), dim=-1)
    del perf_logits
    x_ent = -(p_perf * logp_obs).sum(-1)
    del p_perf, logp_obs
    x_ppl = (x_ent * tmask).sum(1) / tmask.sum(1)

    return {"ppl": ppl.cpu().tolist(), "x_ppl": x_ppl.cpu().tolist(),
            "binoculars": (ppl / x_ppl).cpu().tolist()}


def main() -> None:
    inp = os.environ.get("INPUT", "/content/score_in.parquet")
    out = os.environ.get("OUTPUT", "/content/score_out.parquet")
    batch = int(os.environ.get("BATCH", "4"))
    max_tokens = int(os.environ.get("MAX_TOKENS", "512"))

    df = pd.read_parquet(inp)
    df["generation"] = maybe_normalize(df["generation"].fillna("").tolist())  # NORMALIZE=0: raw
    tok = AutoTokenizer.from_pretrained(OBSERVER)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    observer, performer = load(OBSERVER), load(PERFORMER)

    # sort by length so batches pad less; restore order at the end
    order = df["generation"].str.len().sort_values().index
    res, t0 = {}, time.time()
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        s = score_batch(tok, observer, performer, df.loc[idx, "generation"].tolist(), max_tokens)
        for j, k in enumerate(idx):
            res[k] = {key: s[key][j] for key in s}
        if (i // batch) % 20 == 0:
            print(f"{i + len(idx)}/{len(df)} ({time.time() - t0:.0f}s)", flush=True)
    scored = pd.DataFrame.from_dict(res, orient="index").loc[df.index]
    pd.concat([df[["id"]], scored], axis=1).to_parquet(out, index=False)
    n = len(df)
    print(f"scored {n} texts in {time.time() - t0:.0f}s "
          f"({n / (time.time() - t0):.1f} texts/s) -> {out}")


if __name__ == "__main__":
    main()
