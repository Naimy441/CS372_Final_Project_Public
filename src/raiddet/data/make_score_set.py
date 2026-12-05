"""Build a scoring set: RAID test texts plus the 2026 generations.

Used for zero-shot detectors and for evaluating trained classifiers on both
the in-distribution RAID test split and the new 2026 models.

Output parquet columns: id, generation, label, model, domain, attack, source
where source is "raid" or "gen2026".

Usage:
    python -m raiddet.data.make_score_set --per-class 1000 --attacks none \
        --out data/processed/score_pilot.parquet

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

COLS = ["id", "generation", "label", "model", "domain", "attack", "source"]


def build(raid_test: pd.DataFrame, gen: pd.DataFrame | None, per_class: int,
          attacks: list[str] | None, seed: int = 372) -> pd.DataFrame:
    r = raid_test if attacks is None else raid_test[raid_test["attack"].isin(attacks)]
    r = pd.concat([g.sample(min(per_class, len(g)), random_state=seed)
                   for _, g in r.groupby("label")])
    r = r.assign(source="raid")
    parts = [r[COLS]]
    if gen is not None and len(gen):
        parts.append(gen.assign(label=1, source="gen2026")[COLS])
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raid-test", default="data/processed/raid_test.parquet")
    ap.add_argument("--from-sample", default=None,
                    help="use the full test split of this RAID sample parquet instead "
                         "(more human texts per attack than the capped test file)")
    ap.add_argument("--gen", default="data/gen2026/gen2026.parquet")
    ap.add_argument("--per-class", type=int, default=1000)
    ap.add_argument("--attacks", default="none", help="comma list, or 'all'")
    ap.add_argument("--out", default="data/processed/score_pilot.parquet")
    args = ap.parse_args()

    attacks = None if args.attacks == "all" else args.attacks.split(",")
    gen = pd.read_parquet(args.gen) if Path(args.gen).exists() else None
    if args.from_sample:
        from raiddet.data.make_splits import label_and_split
        raid = label_and_split(pd.read_parquet(args.from_sample))
        raid_test = raid[raid["split"] == "test"]
    else:
        raid_test = pd.read_parquet(args.raid_test)
    df = build(raid_test, gen, args.per_class, attacks)
    df.to_parquet(args.out, index=False)
    print(df.groupby(["source", "label"]).size().to_string())


if __name__ == "__main__":
    main()
