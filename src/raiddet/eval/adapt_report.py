"""Report for the 2026-adaptation and lookalike-folding experiments (JOBS["adapt2026"]).

Inputs: results/final/adapt2026/<run>/scores_*.parquet (copied from the Kaggle
job without model weights), results/final/ours/ (the unchanged final model),
data/gen2026/split2026.json (which titles were in the 2026 training pool).

1. Lookalike folding (homoglyph defence): the unchanged final model scored
   with and without ``fold_confusables``, on the full test sets and the same
   threshold rule as the headline (5% FPR on clean RAID-test humans).
   -> results/final/adapt2026/homoglyph.csv
2. How much 2026 text? Runs that continue training the final model with k
   clean 2026 texts (+3 attacked copies each), k in 0..all, scored on the
   held-out 2026 test half. -> amount.csv, amount.png
3. Leave one generator out: the held-out generator's TPR when it was not in the
   2026 pool, next to k=0 and to the run that saw all five. -> leave_one_out.csv
4. Open vs closed: train on the three open models' pool texts only (or the two
   closed models' only) and test on every generator. -> groups.csv

For 2 and 3 the threshold is set at 5% FPR on clean RAID-test human texts whose
titles were *not* in the 2026 training pool (the 2026 texts were written from
the titles of those humans, so training on a title could shift its human's score).
TPR confidence intervals: 95% bootstrap over AI texts, threshold fixed.

    PYTHONPATH=src python -m raiddet.eval.adapt_report

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("results/final/adapt2026")
OURS = Path("results/final/ours")
MODELS = ["Phi-4-mini-instruct", "Qwen3.5-4B", "SmolLM3-3B", "claude-haiku-5-5", "gpt-6-luna"]
SHORT = {"Phi-4-mini-instruct": "Phi-4-mini", "Qwen3.5-4B": "Qwen3.5", "SmolLM3-3B": "SmolLM3",
         "claude-haiku-5-5": "Haiku 5.5", "gpt-6-luna": "GPT-6 Luna"}
RNG = np.random.default_rng(372)


def thr_at(humans: pd.Series) -> float:
    return float(np.quantile(humans, 0.95, method="higher"))


def tpr(scores: pd.Series, thr: float) -> float:
    return float((scores > thr).mean()) if len(scores) else float("nan")


def ci(scores: pd.Series, thr: float, n: int = 2000) -> tuple[float, float]:
    hit = (scores.to_numpy() > thr).astype(float)
    means = hit[RNG.integers(0, len(hit), (n, len(hit)))].mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


# ------------------------------------------------------------ 1. folding
def homoglyph() -> pd.DataFrame:
    rows = []
    for name, d, suffix in [("without folding", OURS, ""), ("with folding", ROOT / "score_main", "")]:
        test = pd.read_parquet(d / "scores_test.parquet")
        g = pd.read_parquet(d / "scores_gen2026.parquet")
        ga = pd.read_parquet(d / "scores_gen2026_attacked.parquet")
        clean = test[test["attack"] == "none"]
        thr = thr_at(clean.loc[clean["label"] == 0, "score"])
        hg = test[test["attack"] == "homoglyph"]
        att = test[test["attack"] != "none"]
        rows.append({
            "model": name,
            "RAID clean TPR": tpr(clean.loc[clean["label"] == 1, "score"], thr),
            "RAID attacked TPR": tpr(att.loc[att["label"] == 1, "score"], thr),
            "RAID attacked human FPR": tpr(att.loc[att["label"] == 0, "score"], thr),
            "homoglyph AI TPR (RAID)": tpr(hg.loc[hg["label"] == 1, "score"], thr),
            "homoglyph human FPR (RAID)": tpr(hg.loc[hg["label"] == 0, "score"], thr),
            "2026 clean TPR": tpr(g["score"], thr),
            "2026 attacked TPR": tpr(ga["score"], thr),
            "homoglyph TPR (2026)": tpr(ga.loc[ga["attack"] == "homoglyph", "score"], thr),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------ 2 + 3. adaptation
def parse(run: str) -> dict:
    """Run name -> kind, k, seed, excluded generator. A trailing _s<n> marks a repeat with another seed."""
    m = re.fullmatch(r"(kall|open_only|closed_only|loo_.+)_s(\d+)", run)
    if m:
        return {**parse(m[1]), "seed": int(m[2]), "base": m[1]}
    if run == "k0":
        return {"kind": "amount", "k": 0, "seed": 0, "excluded": ""}
    if run == "kall":
        return {"kind": "amount", "k": -1, "seed": 1, "excluded": ""}
    m = re.fullmatch(r"k(\d+)_s(\d+)", run)
    if m:
        return {"kind": "amount", "k": int(m[1]), "seed": int(m[2]), "excluded": ""}
    if run in ("open_only", "closed_only"):
        return {"kind": "group", "k": -1, "seed": 1, "excluded": ""}
    if run.startswith("loo_"):
        return {"kind": "loo", "k": -1, "seed": 1, "excluded": run[4:]}
    return {"kind": "other", "k": np.nan, "seed": np.nan, "excluded": ""}


def adapt_rows() -> pd.DataFrame:
    trained_titles = set(json.loads(Path("data/gen2026/split2026.json").read_text())["train_source_ids"])
    # the 2026 test half (same rule as raiddet.data.split2026; ids end with the source title's id)
    from raiddet.data.split2026 import in_train
    g26 = pd.read_parquet("data/processed/upload/gen2026.parquet")
    test_ids = set(g26.loc[~g26["id"].str.rsplit(":", n=1).str[1].map(in_train), "id"])
    runs = {"main (no folding)": OURS, **{d.name: d for d in sorted(ROOT.iterdir())
                                          if d.is_dir() and (d / "scores_test.parquet").exists()}}
    rows = []
    for run, d in runs.items():
        test = pd.read_parquet(d / "scores_test.parquet")
        if run == "main (no folding)":
            g = pd.read_parquet(d / "scores_gen2026.parquet")
            g = g[g["id"].isin(test_ids)]
            ga = pd.read_parquet(d / "scores_gen2026_attacked.parquet")
            ga = ga[ga["id"].str.rsplit(":", n=1).str[0].isin(test_ids)]
        else:
            g = pd.read_parquet(d / "scores_gen2026_test.parquet")
            ga = pd.read_parquet(d / "scores_gen2026_test_attacked.parquet")
        clean = test[test["attack"] == "none"]
        hum = clean[(clean["label"] == 0) & ~clean["id"].isin(trained_titles)]["score"]
        thr = thr_at(hum)
        att = test[test["attack"] != "none"]
        lo, hi = ci(g["score"], thr)
        cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
        row = {"run": run, **(parse(run) if run != "main (no folding)" else
                             {"kind": "ref", "k": np.nan, "seed": np.nan, "excluded": ""}),
               "extra_clean_texts": cfg.get("extra_clean_texts", 0), "n_threshold_humans": len(hum),
               "RAID clean": tpr(clean.loc[clean["label"] == 1, "score"], thr),
               "RAID attacked": tpr(att.loc[att["label"] == 1, "score"], thr),
               "2026 clean": tpr(g["score"], thr), "2026 clean lo": lo, "2026 clean hi": hi,
               "2026 attacked": tpr(ga["score"], thr)}
        for m in MODELS:
            s = g.loc[g["model"] == m, "score"]
            row[SHORT[m]] = tpr(s, thr)
            row[SHORT[m] + " lo"], row[SHORT[m] + " hi"] = ci(s, thr)
        rows.append(row)
    t = pd.DataFrame(rows)
    t["base"] = t["base"].fillna(t["run"]) if "base" in t else t["run"]
    return t


def by_base(t: pd.DataFrame) -> pd.DataFrame:
    """Mean over seeds per run (repeats share a base name), with the min and max as 'min'/'max' columns."""
    num = t.select_dtypes("number").columns
    g = t.groupby("base")
    out = g[list(num)].mean()
    for c in [*SHORT.values(), "2026 clean", "RAID clean"]:
        out[c + " min"], out[c + " max"] = g[c].min(), g[c].max()
    out["n_seeds"] = g.size()
    return out


def amount(t: pd.DataFrame) -> pd.DataFrame:
    a = t[t["kind"] == "amount"].copy()
    a["clean texts added"] = a["extra_clean_texts"]
    cols = ["RAID clean", "RAID attacked", "2026 clean", "2026 attacked", *SHORT.values()]
    out = a.groupby("clean texts added")[cols].agg(["mean", "min", "max"])
    out.columns = [f"{c} {s}" if s != "mean" else c for c, s in out.columns]
    return out.reset_index()


def plot_amount(a: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = a["clean texts added"]
    for name in SHORT.values():
        ax.plot(x, 100 * a[name], marker="o", label=name)
    ax.plot(x, 100 * a["2026 clean"], marker="s", color="black", lw=2.5, label="all 2026 (test half)")
    ax.plot(x, 100 * a["RAID clean"], ls="--", color="grey", label="RAID 2023 clean")
    ax.set_xscale("symlog", linthresh=100)
    ax.set_xticks(list(x)); ax.set_xticklabels([str(int(v)) for v in x])
    ax.set(xlabel="clean 2026 texts added to training (+3 attacked copies each)",
           ylabel="TPR @ 5% FPR (%)", title="How much 2026 text closes the gap?", ylim=(40, 101))
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def leave_one_out(t: pd.DataFrame) -> pd.DataFrame:
    by = by_base(t)
    rows = []
    for m in MODELS:
        s = SHORT[m]
        rows.append({"held-out generator": s,
                     "final model (no 2026 training)": by.loc["k0", s],
                     "2026 pool without it": by.loc["loo_" + m, s],
                     "lo": by.loc["loo_" + m, s + " lo"], "hi": by.loc["loo_" + m, s + " hi"],
                     "seed min": by.loc["loo_" + m, s + " min"], "seed max": by.loc["loo_" + m, s + " max"],
                     "n_seeds": by.loc["loo_" + m, "n_seeds"],
                     "2026 pool with it": by.loc["kall", s]})
    return pd.DataFrame(rows)


def groups(t: pd.DataFrame) -> pd.DataFrame:
    by = by_base(t)
    runs = [r for r in ["k0", "open_only", "closed_only", "kall"] if r in by.index]
    names = {"k0": "no 2026 text", "open_only": "open models only", "closed_only": "closed models only",
             "kall": "all five"}
    cols = [*SHORT.values(), "2026 clean", "RAID clean", "n_seeds"]
    return by.loc[runs, cols].rename(index=names).rename_axis("2026 training texts from").reset_index()


def main() -> None:
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    h = homoglyph(); h.to_csv(ROOT / "homoglyph.csv", index=False)
    print("== lookalike folding (full test sets)\n", (h.set_index("model") * 100).round(1).T)
    t = adapt_rows(); t.to_csv(ROOT / "runs.csv", index=False)
    a = amount(t); a.to_csv(ROOT / "amount.csv", index=False); plot_amount(a, ROOT / "amount.png")
    show = ["clean texts added", "RAID clean", "2026 clean", "2026 attacked", *SHORT.values()]
    print("== amount (2026 test half; mean over seeds)\n", a[show].set_index("clean texts added").mul(100).round(1))
    lo = leave_one_out(t); lo.to_csv(ROOT / "leave_one_out.csv", index=False)
    print("== leave one generator out\n", lo.set_index("held-out generator").drop(columns="n_seeds").mul(100).round(1))
    if "open_only" in set(t["run"]):
        g = groups(t); g.to_csv(ROOT / "groups.csv", index=False)
        print("== open vs closed\n", g.set_index("2026 training texts from").drop(columns="n_seeds").mul(100).round(1))
    print("== reference rows\n", t[t["kind"].isin(["ref"]) | t["run"].isin(["k0", "kall"])][
        ["run", "n_threshold_humans", "RAID clean", "2026 clean", "2026 clean lo", "2026 clean hi"]].round(3))


if __name__ == "__main__":
    main()
