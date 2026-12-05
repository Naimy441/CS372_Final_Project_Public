"""Build the generation job list for the 2026 test set.

For each RAID domain I take N human documents from my *test* split (so the
detector never trains on their human versions) and reuse RAID's own chat-model
prompt for that document, e.g.
    Write the abstract for the academic paper titled "<title>".
RAID capped length with max_tokens; current APIs and CLIs are reasoning models
where that is unreliable, so instead I append one sentence asking for roughly
the paired human text's length. This deviation is documented in the README.

Output: data/jobs/jobs_2026.parquet with columns
    job_id, domain, source_id, title, prompt, raid_prompt, target_words, human_words

Usage:
    python -m raiddet.gen.build_jobs --per-domain 150

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from raiddet.data.splits import add_split_column

# RAID's chat models; their prompt column holds the instruction-style prompt.
CHAT_MODELS = ["chatgpt", "gpt4", "llama-chat", "mistral-chat", "mpt-chat", "cohere-chat"]


def chat_prompts(raid: pd.DataFrame) -> pd.Series:
    """source_id -> RAID chat prompt (one per source document)."""
    chat = raid[raid["model"].isin(CHAT_MODELS) & raid["prompt"].notna()]
    return chat.drop_duplicates("source_id").set_index("source_id")["prompt"]


def build(raid: pd.DataFrame, per_domain: int, seed: int = 372) -> pd.DataFrame:
    raid = add_split_column(raid)
    humans = raid[(raid["model"] == "human") & (raid["attack"] == "none") & (raid["split"] == "test")]
    humans = humans.assign(human_words=humans["generation"].str.split().str.len())
    prompts = chat_prompts(raid)
    humans = humans[humans["source_id"].isin(prompts.index)]

    picked = pd.concat(
        [g.sample(min(per_domain, len(g)), random_state=seed) for _, g in humans.groupby("domain")],
        ignore_index=True,
    )
    picked["raid_prompt"] = picked["source_id"].map(prompts)
    picked["target_words"] = (picked["human_words"].clip(lower=50, upper=600) / 10).round().astype(int) * 10
    picked["prompt"] = picked["raid_prompt"].str.rstrip() + (
        " The text should be about " + picked["target_words"].astype(str)
        + " words long. Output only the text itself."
    )
    picked["job_id"] = picked["domain"] + ":" + picked["source_id"].astype(str)
    cols = ["job_id", "domain", "source_id", "title", "prompt", "raid_prompt",
            "target_words", "human_words"]
    # interleave domains so a partial run still covers every domain
    picked["rank"] = picked.groupby("domain").cumcount()
    return picked.sort_values(["rank", "domain"])[cols].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raid", default="data/raw/raid_sample.parquet")
    ap.add_argument("--per-domain", type=int, default=150)
    ap.add_argument("--out", default="data/jobs/jobs_2026.parquet")
    args = ap.parse_args()

    jobs = build(pd.read_parquet(args.raid), args.per_domain)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    jobs.to_parquet(args.out, index=False)
    print(jobs.groupby("domain").size().to_string())
    print(f"wrote {len(jobs)} jobs to {args.out}")


if __name__ == "__main__":
    main()
