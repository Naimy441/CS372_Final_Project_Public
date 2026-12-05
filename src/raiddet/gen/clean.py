"""Clean raw generations into the 2026 test set.

Steps, each logged with how many rows it removes or changes:
1. drop failed / empty generations;
2. strip chat wrappers: "Sure! Here's ...", "Title: ...", a title heading or
   bold title line, a repeated title, closing offers, and all markdown heading
   marks and bold (RAID human text is plain text)
3. drop refusals;
4. drop texts under 40 words;
5. drop exact duplicates.

Output: data/gen2026/gen2026.parquet in RAID's column layout
(id, source_id, model, decoding, repetition_penalty, attack, domain, title,
generation) plus target_words / human_words for length analysis.

Usage:
    python -m raiddet.gen.clean --in-dir data/generated --out data/gen2026/gen2026.parquet

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

PREAMBLE = re.compile(
    r"^\s*(sure|certainly|of course|absolutely|here('s| is| are)|okay|ok)\b[^\n]*[:.!]\s*\n+",
    re.IGNORECASE,
)
TITLE_LINE = re.compile(r"^\s*(#+\s*|title:\s*)[^\n]{0,200}\n+", re.IGNORECASE)
BOLD_FIRST_LINE = re.compile(r"^\s*\*\*([^\n]{0,200})\*\*\s*\n+")
MD_HEADING = re.compile(r"^[ \t]*#{1,6}[ \t]*", re.MULTILINE)
CLOSING = re.compile(
    r"\n+[^\n]*(let me know|i hope this|feel free to|would you like)[^\n]*\s*$", re.IGNORECASE
)
REFUSAL = re.compile(
    r"^\s*(i(['\u2019]m| am) sorry|i can(['\u2019]|no)t (help|write|assist|reproduce|create)"
    r"|as an ai|which [^\n]{0,80}do you mean)",
    re.IGNORECASE,
)
MARKDOWN_BOLD = re.compile(r"\*\*(.+?)\*\*")
# *italic* / _italic_ markers: 5-10% of 2026 texts vs <1% of RAID texts, so left in
# they would be a formatting shortcut for any detector. List markers are kept
# (RAID's own AI recipes use numbered steps too).
MARKDOWN_ITALIC = re.compile(r"(?<![*\w])\*(?![\s*])([^*\n]{1,120}?)(?<!\s)\*(?![*\w])"
                             r"|(?<![_\w])_(?![\s_])([^_\n]{1,120}?)(?<!\s)_(?![_\w])")
HR = re.compile(r"^\s*(---+|\*\*\*+)\s*$", re.MULTILINE)


def strip_wrappers(text: str, title: str | None) -> str:
    t = text.strip()
    t = PREAMBLE.sub("", t, count=1)
    t = TITLE_LINE.sub("", t, count=1)
    m = BOLD_FIRST_LINE.match(t)
    if m and title and _same_title(m.group(1), title):
        t = t[m.end():]
    if title and t.lower().startswith(title.lower().strip(' "')):
        first_nl = t.find("\n")
        if 0 <= first_nl <= len(title) + 10:
            t = t[first_nl:].lstrip()
    t = CLOSING.sub("", t)
    t = HR.sub("", t)
    t = MARKDOWN_BOLD.sub(r"\1", t)
    t = MARKDOWN_ITALIC.sub(lambda m: m.group(1) or m.group(2), t)
    # RAID's human texts are plain text: drop remaining heading marks so markdown
    # can't act as a shortcut feature (list bullets are kept; humans use them too)
    t = MD_HEADING.sub("", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def _same_title(line: str, title: str) -> bool:
    norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()  # noqa: E731
    a, b = norm(line), norm(title)
    return bool(a) and (a in b or b in a)


def load_generated(in_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(in_dir.glob("*.jsonl")):
        with p.open() as f:
            rows += [json.loads(l) for l in f if l.strip()]
    return pd.DataFrame(rows)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log = {"raw": len(df)}
    df = df[df["text"].notna() & (df["text"].str.strip() != "")].copy()
    log["after_drop_empty"] = len(df)
    df["generation"] = [strip_wrappers(t, ti) for t, ti in zip(df["text"], df["title"])]
    log["changed_by_stripping"] = int((df["generation"] != df["text"].str.strip()).sum())
    df = df[~df["generation"].str.match(REFUSAL)]
    log["after_drop_refusals"] = len(df)
    df["gen_words"] = df["generation"].str.split().str.len()
    df = df[df["gen_words"] >= 40]
    log["after_min_length"] = len(df)
    df = df.drop_duplicates("generation")
    log["after_dedupe"] = len(df)

    for col, default in [("decoding", "default"), ("repetition_penalty", "default")]:
        if col not in df:
            df[col] = default
        df[col] = df[col].fillna(default)
    df["attack"] = "none"
    df["id"] = df["model"] + ":" + df["job_id"]
    cols = ["id", "source_id", "model", "decoding", "repetition_penalty", "attack",
            "domain", "title", "generation", "gen_words", "target_words", "human_words"]
    return df[cols].reset_index(drop=True), log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="data/generated")
    ap.add_argument("--out", default="data/gen2026/gen2026.parquet")
    args = ap.parse_args()

    df, log = clean(load_generated(Path(args.in_dir)))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(json.dumps(log, indent=2))
    print(df.groupby(["model", "domain"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
