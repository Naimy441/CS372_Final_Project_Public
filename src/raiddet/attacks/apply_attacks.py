"""Apply RAID's adversarial attacks to the 2026 test set.

Uses RAID's own attack code (vendored, MIT licence, in third_party/raid_attacks)
with RAID's own mutation rates, so attacked 2026 texts are comparable to RAID's.

Included (CPU-only): homoglyph, number, article_deletion, insert_paragraphs,
upper_lower, whitespace, zero_width_space, alternative_spelling.
Left out: synonym (needs a 7 GB fastText model), paraphrase (needs an 11B
T5 model) and perplexity_misspelling (GPT-2 scoring per word; slow on CPU).

Every clean text gets every included attack, so each attack can be compared
on exactly the same texts.

Usage:
    python -m raiddet.attacks.apply_attacks \
        --in data/gen2026/gen2026.parquet --out data/gen2026/gen2026_attacked.parquet

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import argparse
import random
import sys
import warnings
from pathlib import Path

import pandas as pd

VENDOR = Path(__file__).resolve().parents[3] / "third_party" / "raid_attacks"
ATTACKS = ["homoglyph", "number", "article_deletion", "insert_paragraphs",
           "upper_lower", "whitespace", "zero_width_space", "alternative_spelling"]


def load_attackers() -> dict:
    sys.path.insert(0, str(VENDOR))
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    from attackers.alter_number import AlterNumbersAttack
    from attackers.alternative_spelling import AlternativeSpellingAttack
    from attackers.article_deletion import ArticleDeletionAttack
    from attackers.homoglyph import HomoglyphAttack
    from attackers.insert_paragraphs import InsertParagraphsAttack
    from attackers.upper_lower import UpperLowerFlipAttack
    from attackers.whitespace import WhiteSpaceAttack
    from attackers.zero_width_space import ZeroWidthSpaceAttack

    # same mutation rates as RAID's get_attack()
    return {
        "homoglyph": HomoglyphAttack(1.0),
        "number": AlterNumbersAttack(0.5),
        "article_deletion": ArticleDeletionAttack(0.5),
        "insert_paragraphs": InsertParagraphsAttack(0.5),
        "upper_lower": UpperLowerFlipAttack(0.05),
        "whitespace": WhiteSpaceAttack(0.2),
        "zero_width_space": ZeroWidthSpaceAttack(1.0),
        "alternative_spelling": AlternativeSpellingAttack(1.0),
    }


def attack_all(df: pd.DataFrame, seed: int = 372) -> pd.DataFrame:
    random.seed(seed)
    attackers = load_attackers()
    rows = []
    for rec in df.to_dict("records"):
        for name, atk in attackers.items():
            res = atk.attack(rec["generation"])
            rows.append({**rec, "id": f"{rec['id']}:{name}", "attack": name,
                         "generation": res["generation"]})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="data/gen2026/gen2026.parquet")
    ap.add_argument("--out", default="data/gen2026/gen2026_attacked.parquet")
    args = ap.parse_args()

    clean = pd.read_parquet(args.inp)
    attacked = attack_all(clean)
    attacked.to_parquet(args.out, index=False)
    print(f"{len(clean)} clean texts x {len(ATTACKS)} attacks = {len(attacked)} rows -> {args.out}")


if __name__ == "__main__":
    main()
