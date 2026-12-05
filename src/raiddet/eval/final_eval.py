"""Final evaluation: every detector on the same texts, with the same rule.

Texts
    RAID test split (my split, held out by source document): human + 2023-model AI,
        clean and with RAID's 11 attacks
    RAID-2026: 3,466 AI texts from 5 current models, clean and with 8 attacks

Detectors (higher score = more AI-like)
    ours        ModernBERT + LoRA fine-tuned on RAID train
    binoculars  zero-shot (Qwen2.5-1.5B pair), negated
    perplexity  zero-shot, negated
    rb_gpt2     published: OpenAI RoBERTa-base GPT-2 output detector
    rb_cgpt     published: Hello-SimpleAI RoBERTa ChatGPT detector (HC3)
    ensemble    logistic regression on [ours, binoculars, perplexity],
                cross-fitted on two halves of the RAID test split

Rule: each detector's threshold is set once, at 5% false-positive rate on the
*clean* RAID-test human texts, and then applied everywhere (attacked human
texts can therefore show a higher false-positive rate - that is a finding).

    PYTHONPATH=src python -m raiddet.eval.final_eval

Inputs (committed): results/final/ours/ (my final run's score files, copied from
the Kaggle 'main' job) and results/final/baselines/ (pub_*, zs_* from 'score2026').

Writes results/final/*.csv and *.png.
AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from raiddet.eval.metrics import threshold_at_fpr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

UP = Path("data/processed/upload")
SETS = ["raid_test", "gen2026", "gen2026_attacked"]
OUT = Path("results/final")
FPR = 0.05
DETECTORS = ["ours", "ensemble", "binoculars", "perplexity", "rb_gpt2", "rb_cgpt"]
LABELS = {"ours": "Mine (ModernBERT+LoRA)", "ensemble": "Mine + zero-shot ensemble",
          "binoculars": "Binoculars (zero-shot)", "perplexity": "Perplexity (zero-shot)",
          "rb_gpt2": "RoBERTa GPT-2 detector (published)",
          "rb_cgpt": "RoBERTa ChatGPT detector (published)"}
ORDER = ["RAID 2023 clean", "RAID 2023 attacked", "2026 clean", "2026 attacked"]


def load(ours_dir: Path, score_dir: Path) -> pd.DataFrame:
    """score_dir: Kaggle 'score2026' job - zero-shot and published detectors, all on
    normalized text."""
    frames = []
    for s in SETS:
        meta = pd.read_parquet(UP / f"{s}.parquet").drop(columns=["generation"])
        meta["era"] = "RAID 2023" if s == "raid_test" else "2026"
        ours = pd.read_parquet(ours_dir / f"scores_{'test' if s == 'raid_test' else s}.parquet")
        zs = pd.read_parquet(score_dir / f"zs_{s}.parquet")
        pub = pd.read_parquet(score_dir / f"pub_{s}.parquet")
        m = (meta.merge(ours[["id", "score"]].rename(columns={"score": "ours"}), on="id")
                 .merge(zs[["id", "ppl", "binoculars"]], on="id")
                 .merge(pub, on="id"))
        assert len(m) == len(meta), f"{s}: lost rows when joining scores ({len(m)} vs {len(meta)})"
        frames.append(m)
    df = pd.concat(frames, ignore_index=True)
    df["binoculars"] = -df["binoculars"]  # low Binoculars / perplexity = AI
    df["perplexity"] = -df.pop("ppl")
    df["attacked"] = df["attack"] != "none"
    df["condition"] = df["era"] + np.where(df["attacked"], " attacked", " clean")
    return df


def add_ensemble(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-fitted stacking: fit on one half of RAID test, score the other half;
    2026 texts get the mean of both fold models (they were never fitted on)."""
    feats = ["ours", "binoculars", "perplexity"]
    x = df[feats].to_numpy(float)
    x[:, 0] = np.log(np.clip(x[:, 0], 1e-6, 1 - 1e-6) / np.clip(1 - x[:, 0], 1e-6, 1))  # logit
    mu, sd = x.mean(0), x.std(0) + 1e-9
    x = (x - mu) / sd
    raid = (df["era"] == "RAID 2023").to_numpy()
    fold = df["id"].map(lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2).to_numpy()
    out = np.zeros(len(df))
    coefs = []
    for k in (0, 1):
        fit = raid & (fold == k)
        lr = LogisticRegression(max_iter=1000).fit(x[fit], df["label"].to_numpy()[fit])
        coefs.append(lr.coef_[0])
        other = raid & (fold != k)
        out[other] = lr.decision_function(x[other])
        out[~raid] += lr.decision_function(x[~raid]) / 2
    df["ensemble"] = out
    pd.DataFrame(coefs, columns=feats, index=["fold0", "fold1"]).to_csv(OUT / "ensemble_weights.csv")
    return df


def thresholds(df: pd.DataFrame) -> dict[str, float]:
    human = df[(df["label"] == 0) & ~df["attacked"]]
    return {d: threshold_at_fpr(human[d].to_numpy(float), FPR) for d in DETECTORS}


def boot_ci(hits: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(hits, (n, len(hits))).mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def headline(df: pd.DataFrame, thr: dict) -> pd.DataFrame:
    rows = []
    for d in DETECTORS:
        for cond in ORDER:
            ai = df[(df["condition"] == cond) & (df["label"] == 1)]
            humans = df[(df["label"] == 0) & (df["attacked"] == cond.endswith("attacked"))]
            hits = (ai[d] > thr[d]).to_numpy()
            lo, hi = boot_ci(hits)
            y = np.r_[np.zeros(len(humans)), np.ones(len(ai))]
            rows.append({"detector": d, "condition": cond, "n_ai": len(ai),
                         "tpr@5%fpr": hits.mean(), "ci_low": lo, "ci_high": hi,
                         "fpr_on_matching_humans": float((humans[d] > thr[d]).mean()),
                         "auroc": roc_auc_score(y, np.r_[humans[d], ai[d]])})
    return pd.DataFrame(rows)


def breakdown(df: pd.DataFrame, thr: dict, by: str, mask: pd.Series) -> pd.DataFrame:
    ai = df[mask & (df["label"] == 1)]
    t = {d: ai.groupby(by)[d].apply(lambda s, d=d: float((s > thr[d]).mean())) for d in DETECTORS}
    out = pd.DataFrame(t)
    out.insert(0, "n", ai.groupby(by).size())
    return out


def human_fpr_by_attack(df: pd.DataFrame, thr: dict) -> pd.DataFrame:
    h = df[df["label"] == 0]
    return pd.DataFrame({d: h.groupby("attack")[d].apply(lambda s, d=d: float((s > thr[d]).mean()))
                         for d in DETECTORS})


def plot_headline(h: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.8))
    w = 0.8 / len(DETECTORS)
    colors = ["#c0392b", "#e67e22", "#2c7fb8", "#7fcdbb", "#7f8c8d", "#bdc3c7"]
    for i, d in enumerate(DETECTORS):
        t = h[h["detector"] == d].set_index("condition").loc[ORDER]
        xs = np.arange(len(ORDER)) + (i - len(DETECTORS) / 2 + 0.5) * w
        ax.bar(xs, t["tpr@5%fpr"], w, color=colors[i], label=LABELS[d],
               yerr=[t["tpr@5%fpr"] - t["ci_low"], t["ci_high"] - t["tpr@5%fpr"]], capsize=2)
    ax.set_xticks(np.arange(len(ORDER)), ORDER)
    ax.set_ylabel("AI texts caught (TPR) at 5% FPR")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    ax.set_title("Detection at a fixed 5% false-positive rate (threshold set on clean RAID human text)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_heat(t: pd.DataFrame, path: Path, title: str) -> None:
    t = t[DETECTORS]
    fig, ax = plt.subplots(figsize=(1.3 * len(DETECTORS) + 2, 0.42 * len(t) + 1.6))
    im = ax.imshow(t.to_numpy(float), cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(DETECTORS)), [LABELS[d].split(" (")[0] for d in DETECTORS],
                  rotation=25, ha="right", fontsize=8)
    ax.set_yticks(range(len(t)), t.index, fontsize=8)
    for (i, j), v in np.ndenumerate(t.to_numpy(float)):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="results/final/ours", help="dir with scores_test / scores_gen2026*.parquet")
    ap.add_argument("--baselines", default="results/final/baselines", help="dir with pub_*.parquet, zs_*.parquet")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    df = add_ensemble(load(Path(a.ours), Path(a.baselines)))
    thr = thresholds(df)
    pd.Series(thr).to_csv(OUT / "thresholds.csv", header=["threshold"])
    df.to_parquet(OUT / "all_scores.parquet", index=False)

    h = headline(df, thr)
    h.to_csv(OUT / "headline.csv", index=False)
    plot_headline(h, OUT / "headline.png")
    clean, raid = ~df["attacked"], df["era"] == "RAID 2023"
    gen = breakdown(df, thr, "model", clean)
    gen.to_csv(OUT / "by_generator_clean.csv")
    plot_heat(gen.drop(columns="n"), OUT / "by_generator_clean.png",
              "AI texts caught at 5% FPR, by generator (clean text)")
    att = breakdown(df, thr, "attack", df["era"] == "2026").join(
        breakdown(df, thr, "attack", raid).add_suffix("_raid"))
    att.to_csv(OUT / "by_attack.csv")
    plot_heat(breakdown(df, thr, "attack", df["era"] == "2026").drop(columns="n"),
              OUT / "by_attack_2026.png", "AI texts caught at 5% FPR, by attack (2026 models)")
    human_fpr_by_attack(df, thr).to_csv(OUT / "human_fpr_by_attack.csv")
    breakdown(df, thr, "domain", clean & (df["era"] == "2026")).to_csv(OUT / "by_domain_2026_clean.csv")
    breakdown(df, thr, "domain", clean & raid).to_csv(OUT / "by_domain_raid_clean.csv")
    dec = df.assign(dec=df["decoding"] + np.where(df["repetition_penalty"] == "yes", "+rep", ""))
    breakdown(dec, thr, "dec", clean).to_csv(OUT / "by_decoding_clean.csv")

    pd.set_option("display.width", 200)
    print(h.pivot(index="detector", columns="condition", values="tpr@5%fpr")[ORDER].round(3))
    print(gen.round(3))


if __name__ == "__main__":
    main()
