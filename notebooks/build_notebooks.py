"""Build and execute the analysis notebooks from cell lists in this file.

Keeping notebook source here (plain Python) makes it reviewable in git; the
executed .ipynb files with outputs are committed next to it.

    .venv/bin/python notebooks/build_notebooks.py 01_data      # or 02_results, 03_error_analysis, all

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

SETUP = """\
import os, sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT); sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
FIG = ROOT / "results" / "figures"; FIG.mkdir(parents=True, exist_ok=True)"""

NB = {}

NB["01_data"] = [
    ("md", """# 01 — Data: RAID sample, splits, and the RAID-2026 test set

This notebook documents every dataset the project uses and checks the properties the
evaluation depends on (no leakage between splits, label balance, length match between
human and AI text). Large raw files (`data/raw`, `data/processed`) are not in git; the
outputs below were produced from them, and the small summary tables are saved to
`results/data_stats/`."""),
    ("code", SETUP + "\nSTATS = ROOT / 'results' / 'data_stats'; STATS.mkdir(parents=True, exist_ok=True)"),
    ("md", """## 1. RAID sample
RAID's train file is 11.8 GB, so `raiddet.data.stream_raid` streams it once and keeps
**all human rows and a deterministic 6% hash sample of AI rows**. Each row is one text with
its generator (`model`), domain, decoding strategy, repetition penalty and adversarial attack."""),
    ("code", """raw = pd.read_parquet("data/raw/raid_sample.parquet",
                      columns=["id", "source_id", "model", "domain", "attack", "decoding", "repetition_penalty"])
print(f"{len(raw):,} rows; {raw.source_id.nunique():,} source documents")
comp = pd.crosstab(raw.model, raw.domain, margins=True)
comp.to_csv(STATS / "raid_sample_model_domain.csv")
comp"""),
    ("code", """pd.crosstab(raw.attack, raw.model == "human").rename(columns={False: "AI", True: "human"})"""),
    ("md", """## 2. Train / validation / test split
Rows are split **by source document** (hash of `source_id`, 80/10/10), so a human article and
all the AI continuations written from its title land in the same split. Training uses a
class-balanced 120k subset; validation and test keep RAID's natural mix. The final evaluation
file (`raid_test` in `data/processed/upload/`) keeps every clean text of the test split plus a
fixed sample per attack."""),
    ("code", """sp = {s: pd.read_parquet(f"data/processed/raid_{s}.parquet", columns=["id", "source_id", "generation", "label", "attack"])
      for s in ["train", "val", "test"]}
ev = pd.read_parquet("data/processed/upload/raid_test.parquet", columns=["id", "label", "attack"])
rows = []
for name, d in [*sp.items(), ("test (final eval file)", ev)]:
    rows.append({"split": name, "texts": len(d), "AI share": d.label.mean().round(3),
                 "clean texts": int((d.attack == "none").sum()),
                 "clean human": int(((d.attack == "none") & (d.label == 0)).sum())})
split_table = pd.DataFrame(rows); split_table.to_csv(STATS / "splits.csv", index=False); split_table"""),
    ("code", """# leakage checks between splits
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    print(f"{a:5s}/{b:5s}  shared ids: {len(set(sp[a].id) & set(sp[b].id))}   "
          f"shared source docs: {len(set(sp[a].source_id) & set(sp[b].source_id))}   "
          f"identical texts: {len(set(sp[a].generation) & set(sp[b].generation))}")
print("(identical texts are RAID duplicates under different source ids; they are dropped from "
      "val/test in data/processed/upload by raiddet.data.make_upload)")"""),
    ("md", """## 3. RAID-2026: the new test set
Five 2026 generators answered RAID's own prompts for the same held-out test documents
(150 per domain for the API models, 50 for each open model), with a target length taken from
the paired human text. Outputs were cleaned (markdown/preamble stripping, refusals and
clarifying questions dropped, min 40 words) and attacked with 8 of RAID's attacks."""),
    ("code", """g = pd.read_parquet("data/gen2026/gen2026.parquet")
counts = pd.crosstab(g.model, g.domain, margins=True); counts.to_csv(STATS / "gen2026_model_domain.csv"); counts"""),
    ("code", """print(json.dumps({k: v for k, v in json.loads(open("logs/clean.log").read().split("}")[0] + "}").items()}, indent=1)
      if Path("logs/clean.log").exists() else "clean log not present")"""),
    ("code", """dec = pd.crosstab(g.model, g.decoding + np.where(g.repetition_penalty == "yes", " + rep. penalty", ""))
dec"""),
    ("md", """### Length match
A detector could cheat by using length. Generations were asked for the paired human text's
length (capped at 600 words); the plot compares AI and paired human lengths."""),
    ("code", """fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for m, d in g.groupby("model"):
    ax[0].scatter(d.human_words.clip(upper=900), d.gen_words.clip(upper=900), s=4, alpha=0.4, label=m)
ax[0].plot([0, 900], [0, 900], "k--", lw=1); ax[0].set(xlabel="paired human text (words)", ylabel="2026 AI text (words)",
                                                        title="Length of each 2026 text vs its human pair")
ax[0].legend(markerscale=4, fontsize=8)
ratio = (g.gen_words / g.target_words).groupby(g.model).describe()[["25%", "50%", "75%"]]
ratio.plot.barh(ax=ax[1]); ax[1].set(title="generated / target length (quartiles)", xlabel="ratio")
fig.tight_layout(); fig.savefig(FIG / "gen2026_lengths.png", dpi=150); ratio.round(2)"""),
    ("code", """ga = pd.read_parquet("data/gen2026/gen2026_attacked.parquet", columns=["attack", "model"])
pd.crosstab(ga.attack, ga.model)"""),
    ("md", "### Example texts (first 400 characters)"),
    ("code", """for m, d in g.groupby("model"):
    r = d[d.domain == "reviews"].iloc[0] if (d.domain == "reviews").any() else d.iloc[0]
    print(f"--- {m} | {r.domain} | {r.title[:60]!r}\\n{r.generation[:400]}\\n")"""),
]

NB["02_results"] = [
    ("md", """# 02 — Results: sweeps, final model, and comparison with published detectors

All numbers are **TPR at 5% FPR**: the share of AI texts flagged when the threshold lets
through only 5% of human texts (RAID's headline metric). Thresholds are set on human text
the detector was not trained on."""),
    ("code", SETUP),
    ("md", """## 0. A formatting shortcut, and why every detector sees normalized text

Before comparing detectors I checked whether the task can be solved *without reading
words*. A logistic regression on 14 surface features (line breaks, spacing, quote characters,
...) is trained on RAID train and thresholded at 5% FPR on RAID-test humans."""),
    ("code", """sc = pd.read_csv("results/final/shortcut_check.csv")
sc.pivot(index="set", columns="text", values="tpr@5%fpr").round(3)"""),
    ("md", """On raw text the layout alone catches most AI texts: scraped human text keeps its line
wraps, generated text does not. After `textnorm.normalize` (collapse whitespace, ASCII quotes
and dashes, drop zero-width characters) it is close to chance (5%). The same experiment on the
detector itself: two LoRA runs on 20k texts, one trained on raw and one on normalized text,
each scored on both forms:"""),
    ("code", """rv = pd.read_csv("results/final/raw_vs_norm.csv").set_index(["trained_on", "scored_on"])
(rv * 100).round(1).T"""),
    ("md", """The raw-trained model's 95% on RAID-2026 collapses to 41% once layout is removed (Claude
Haiku 5.5: 92% → 22%): most of its apparent success on the new closed models was layout.
The normalized model barely changes when given raw text, so it reads the words. The final
model is trained on normalized text. The early sweeps below (sections 1–4) were run on raw
text and are used only as *relative* comparisons between configurations."""),
    ("md", "## 1. Hyperparameter sweep (20k-text subset, 1 epoch, raw text, earlier test file)"),
    ("code", """hp = pd.read_csv("results/sweeps/hp/sweep_table.csv"); hp.round(4)"""),
    ("md", "## 2. Optimizer comparison"),
    ("code", """pd.read_csv("results/sweeps/optim/sweep_table.csv").round(4)"""),
    ("md", """## 3. Ablations: what is trained, and whether attacked texts are in training
`lora_no_attacks` keeps only clean texts, which leaves 10,071 of the 20k; `lora_10k` is the
control with the same number of texts drawn from all attacks, so the two differ only in
whether attacked texts are present."""),
    ("code", """abl = pd.concat([pd.read_csv("results/sweeps/ablate/sweep_table.csv"),
                 pd.read_csv("results/sweeps/ablate_ctrl/sweep_table.csv")])
abl[["run", "mode", "train_attacks", "trainable_params", "val_tpr@5%fpr", "test_tpr_no_attack",
     "test_tpr_attacked"]].round(4)"""),
    ("md", "## 4. Seed variance of the chosen configuration"),
    ("code", """seeds = pd.concat([pd.read_csv("results/sweeps/seeds/sweep_table.csv"),
                   pd.read_csv("results/sweeps/ablate/sweep_table.csv").query("run == 'lora'")])
print(seeds[["run", "val_tpr@5%fpr", "test_tpr@5%fpr"]].round(4).to_string(index=False))
print("mean ± sd val TPR:", seeds["val_tpr@5%fpr"].mean().round(4), "±", seeds["val_tpr@5%fpr"].std().round(4))"""),
    ("md", "## 5. Final model: training curves (120k texts, 2 epochs, normalized text)"),
    ("code", """from IPython.display import Image
Image("results/final/main_training_curves.png")"""),
    ("md", "## 6. Headline: every detector on RAID (2023) and RAID-2026, clean and attacked"),
    ("code", """h = pd.read_csv("results/final/headline.csv")
order = ["RAID 2023 clean", "RAID 2023 attacked", "2026 clean", "2026 attacked"]
h.pivot(index="detector", columns="condition", values="tpr@5%fpr")[order].round(3)"""),
    ("code", """Image("results/final/headline.png")"""),
    ("code", """h[["detector", "condition", "tpr@5%fpr", "ci_low", "ci_high", "fpr_on_matching_humans", "auroc"]].round(3)"""),
    ("md", "## 7. By generator (clean text)"),
    ("code", """Image("results/final/by_generator_clean.png")"""),
    ("md", "## 8. More training data matters most on new models"),
    ("code", """small = pd.read_csv("results/final/raw_vs_norm.csv").query("trained_on == 'norm' and scored_on == 'norm'").iloc[0]
final = pd.read_csv("results/final/headline.csv").query("detector == 'ours'").set_index("condition")["tpr@5%fpr"]
pd.DataFrame({"20k texts, 1 epoch": [small["RAID 2023 clean"], small["RAID-2026 clean"]],
              "120k texts, 2 epochs (final)": [final["RAID 2023 clean"], final["2026 clean"]]},
             index=["RAID 2023 clean", "RAID-2026 clean"]).round(3)"""),
    ("md", "## 9. Reproducing the RAID paper's published detectors (Table 15, raw text as in the paper)"),
    ("code", """rep = pd.read_csv("results/final/paper_reproduction.csv")
rep.pivot(index="generator", columns="detector", values=["paper", "ours"]).round(1)"""),
    ("md", """R-B GPT2 reproduces (58.0% vs 59.1% overall). R-B CGPT comes out ~12 points lower than
reported; the paper thresholds on the full RAID test set, while I use a ~1.4k-human sample
and my own split, which moves a 5%-FPR threshold for a detector whose human scores are
spread thinly near the top. The headline comparison (section 6) uses all detectors on
identical texts with an identical rule, so it does not depend on this."""),
    ("md", "## 10. Inference speed (T4 GPU, fp16, batch 64, 256 tokens)"),
    ("code", """inf = json.loads(Path("results/final/ours/summary.json").read_text())["inference"]
pd.DataFrame(inf).T[["n", "seconds", "texts_per_s"]]"""),
    ("md", """## 11. Closing the gap: adding 2026 text to training

The final model continued for one epoch on 24k texts containing *k* clean 2026 texts (+3 attacked
copies each), split from RAID-2026 by title so the held-out half shares no title with training.
k = 0 is the same amount of extra training with RAID text only. Thresholds: 5% FPR on the 806 clean
RAID-test human texts whose titles were never trained on."""),
    ("code", """amt = pd.read_csv("results/final/adapt2026/amount.csv").set_index("clean texts added")
(amt[["RAID clean", "2026 clean", "2026 attacked", "Phi-4-mini", "Qwen3.5", "SmolLM3", "Haiku 5.5", "GPT-6 Luna"]] * 100).round(1)"""),
    ("code", """Image("results/final/adapt2026/amount.png")"""),
    ("md", "### Which 2026 text matters? Leave one generator out, and open vs closed models"),
    ("code", """(pd.read_csv("results/final/adapt2026/leave_one_out.csv").set_index("held-out generator") * 100).round(1)"""),
    ("code", """(pd.read_csv("results/final/adapt2026/groups.csv").set_index("2026 training texts from") * 100).round(1)"""),
    ("md", """A few hundred 2026 texts restore RAID-level detection without hurting 2023 text. The gain comes
from the closed models' texts: open-model texts went through the same prompts and cleaning but do
not help on Haiku or Luna, while either closed model teaches the detector the other. The closed
models were also the only ones sampled with API-default decoding, so "closed style" and
"default decoding" cannot be separated with this data."""),
    ("md", """## 12. Lookalike-letter folding (homoglyph defence)

The same final model, scored with `textnorm.fold_confusables` on (Cyrillic/Greek lookalikes mapped
back to Latin inside Latin-script text). Full test sets, headline threshold rule."""),
    ("code", """(pd.read_csv("results/final/adapt2026/homoglyph.csv").set_index("model").T * 100).round(1)"""),
    ("md", """## 13. The browser model: which quantization is faithful?

Candidates built from the exact fp32 ONNX graph and scored against the PyTorch model. Standard
dynamic int8 also quantizes activations, which ModernBERT's GeGLU outliers do not survive."""),
    ("code", """pd.DataFrame(json.loads(Path("results/final/web_variants.json").read_text())["rows"]).round(3)"""),
    ("code", """pd.DataFrame(json.loads(Path("results/final/web_model_check.json").read_text())["sets"]).round(4)"""),
    ("md", """## 14. Backbone control: RoBERTa trained with my recipe

Same data, LoRA r16, two epochs and early stopping; each model at its own 5%-FPR threshold.
Differences with 95% paired-bootstrap intervals (`src/raiddet/eval/backbone_report.py`)."""),
    ("code", """c = pd.read_csv("results/final/roberta/comparison.csv").set_index("set")
(c[["ModernBERT", "RoBERTa", "diff", "diff lo", "diff hi"]] * 100).round(1)"""),
    ("md", """## 15. Short passages (the demo's sentence view)

Passages cut from held-out human and AI texts, scored by the full-precision model
(`src/app/window_calibration.py`). Short human passages cross the whole-text threshold far
more often than 5%, so the demos give no verdict under 100 words."""),
    ("code", """w = json.loads(Path("results/final/window_calibration.json").read_text())
pd.DataFrame(w["methods"]).T[["median_words", "auroc", "human_flagged_at_whole_text_threshold",
                              "threshold_5pct_fpr", "tpr_val_ai", "tpr_2026_ai"]].astype(float).round(3)"""),
    ("md", """## 16. False alarms on human writing outside RAID

First N words of held-out RAID texts, and public human corpora outside RAID, at the 5%-FPR
threshold of whole RAID-validation human texts (`src/raiddet/eval/human_fpr.py`)."""),
    ("code", """h = json.loads(Path("results/final/human_fpr.json").read_text())
pd.DataFrame(h["length"]).pivot(index="label", columns="first_words", values="flagged_as_AI").round(3)"""),
    ("code", """pd.DataFrame([{k: c[k] for k in ("corpus", "n", "median_words", "flagged_as_AI")} for c in h["corpora"]]).round(3)"""),
]

NB["03_error_analysis"] = [
    ("md", """# 03 — Error analysis

Where does the fine-tuned detector fail, and why? Breakdowns by attack, domain and decoding,
false positives on attacked human text, the effect of length, and concrete failure cases."""),
    ("code", SETUP + """
df = pd.read_parquet("results/final/all_scores.parquet")
thr = pd.read_csv("results/final/thresholds.csv", index_col=0)["threshold"].to_dict()
df["flag"] = df["ours"] > thr["ours"]
print(len(df), "texts;", "threshold (mine):", round(thr["ours"], 4))"""),
    ("md", "## 1. Attacks: AI texts caught (2026 vs RAID) and human texts wrongly flagged"),
    ("code", """att = pd.read_csv("results/final/by_attack.csv", index_col=0)
fp = pd.read_csv("results/final/human_fpr_by_attack.csv", index_col=0)
pd.DataFrame({"2026 caught (mine)": att["ours"], "RAID caught (mine)": att["ours_raid"],
              "human flagged (mine)": fp["ours"], "human flagged (Binoculars)": fp["binoculars"]}).round(3)"""),
    ("code", """Image = __import__("IPython.display", fromlist=["Image"]).Image
Image("results/final/by_attack_2026.png")"""),
    ("md", """**Homoglyphs are a false success.** My detector "catches" 95% of homoglyph-attacked 2026
texts, more than clean ones, but it also flags 70% of homoglyph-attacked *human* texts. It is
not a label shortcut: RAID's training split has homoglyph attacks on human and AI texts in
equal numbers. Lookalike Cyrillic/Greek letters break words into rare sub-word tokens, every
such text looks unusual to the model, and its scores shift up for humans and AI alike: the
median human score rises from 0.005 to 0.45, and the ranking itself degrades (AUROC 0.995 →
0.86; at a homoglyph-specific 5%-FPR threshold only ~51% of AI texts are caught). Normalization
does not map lookalike letters to Latin, so this survives. Paraphrased human text is also
over-flagged (19%); paraphrasing by a model makes human text partly machine-written, so this
is arguably expected. A fix for homoglyphs is to map Unicode confusables to Latin before
scoring."""),
    ("code", """from sklearn.metrics import roc_auc_score
r = df[df.era == "RAID 2023"]
rows = {}
for a in ["none", "homoglyph", "paraphrase", "upper_lower"]:
    x = r[r.attack == a]; h = x.loc[x.label == 0, "ours"]
    rows[a] = {"n": len(x), "AUROC": roc_auc_score(x.label, x.ours), "median human score": h.median(),
               "humans flagged (global threshold)": (h > thr["ours"]).mean(),
               "AI caught at own 5% FPR": (x.loc[x.label == 1, "ours"] > h.quantile(0.95)).mean()}
pd.DataFrame(rows).T.round(3)"""),
    ("code", """hg = df[df.attack == "homoglyph"]
nonlatin = lambda t: sum(0x370 <= ord(c) <= 0x4FF for c in t)
txt = pd.read_parquet("data/processed/upload/raid_test.parquet", columns=["id", "generation"])
hg = hg[hg.era == "RAID 2023"].merge(txt, on="id")
hg["greek_cyrillic_chars"] = hg.generation.map(nonlatin)
hg.groupby("label").agg(n=("flag", "size"), flagged=("flag", "mean"),
                        median_lookalikes=("greek_cyrillic_chars", "median")).round(3)"""),
    ("md", "## 2. Domains"),
    ("code", """pd.concat({"2026": pd.read_csv("results/final/by_domain_2026_clean.csv", index_col=0)[["n", "ours", "binoculars", "rb_gpt2"]],
           "RAID": pd.read_csv("results/final/by_domain_raid_clean.csv", index_col=0)[["n", "ours", "binoculars", "rb_gpt2"]]}, axis=1).round(3)"""),
    ("md", "## 3. Decoding strategy (clean text)"),
    ("code", """pd.read_csv("results/final/by_decoding_clean.csv", index_col=0)[["n", "ours", "ensemble", "binoculars"]].round(3)"""),
    ("md", "## 4. Length: are short texts harder?"),
    ("code", """g = pd.read_parquet("data/gen2026/gen2026.parquet", columns=["id", "gen_words"])
c = df[(df.era == "2026") & ~df.attacked].merge(g, on="id")
c["len_bin"] = pd.cut(c.gen_words, [0, 100, 200, 300, 450, 2000])
t = c.groupby("len_bin", observed=True).agg(n=("flag", "size"), caught=("flag", "mean"))
ax = t["caught"].plot.bar(figsize=(6, 3), title="2026 texts caught by my detector, by length (words)")
ax.set_ylabel("TPR @5% FPR"); plt.tight_layout(); plt.savefig(FIG / "length_effect.png", dpi=150); t.round(3)"""),
    ("md", """## 5. Which 2026 models are missed, and failure cases
Almost all misses come from the two closed 2026 models, the strongest generators in the set;
the small open models are caught almost as reliably as RAID's 2023 models."""),
    ("code", """c26 = df[(df.era == "2026") & ~df.attacked & (df.label == 1)]
c26.groupby("model").agg(n=("flag", "size"), caught=("flag", "mean"),
                         share_of_misses=("flag", lambda f: (~f).sum() / (~c26.flag).sum())).round(3)"""),
    ("md", "Missed 2026 AI texts with the lowest scores, and human texts flagged with the highest scores."),
    ("code", """texts = pd.concat([pd.read_parquet(f"data/processed/upload/{s}.parquet", columns=["id", "generation"])
                   for s in ["raid_test", "gen2026"]])
miss = df[(df.era == "2026") & ~df.attacked & (df.label == 1) & ~df.flag].nsmallest(4, "ours").merge(texts, on="id")
for r in miss.itertuples():
    print(f"--- MISSED  {r.model} | {r.domain} | score {r.ours:.3f}\\n{r.generation[:350]}\\n")"""),
    ("code", """fps = df[(df.label == 0) & ~df.attacked & df.flag].nlargest(4, "ours").merge(texts, on="id")
for r in fps.itertuples():
    print(f"--- FALSE POSITIVE  {r.domain} | score {r.ours:.3f}\\n{r.generation[:350]}\\n")"""),
    ("md", "## 6. Do the detectors fail on the same texts?\nCorrelation of scores on 2026 AI text. Low correlation means the detectors fail on different texts, which is what an ensemble needs; in practice Binoculars is too weak on 2026 text for the ensemble to help much (+0.3 RAID, +0.8 2026 clean, -1.4 2026 attacked; see 02_results)."),
    ("code", """ai26 = df[(df.era == "2026") & (df.label == 1)]
ai26[["ours", "binoculars", "perplexity", "rb_gpt2", "rb_cgpt"]].corr(method="spearman").round(2)"""),
    ("code", """pd.read_csv("results/final/ensemble_weights.csv", index_col=0).round(3)"""),
]


def build(name: str) -> None:
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(src) if kind == "md" else nbformat.v4.new_code_cell(src)
                for kind, src in NB[name]]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NotebookClient(nb, timeout=900, kernel_name="python3",
                   resources={"metadata": {"path": str(HERE)}}).execute()
    nbformat.write(nb, HERE / f"{name}.ipynb")
    print("wrote", HERE / f"{name}.ipynb")


if __name__ == "__main__":
    for n in (NB if sys.argv[1] == "all" else sys.argv[1:]):
        build(n)
