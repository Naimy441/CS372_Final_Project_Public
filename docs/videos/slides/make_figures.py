"""Figures for the two video slide decks (docs/videos/slides/img/).

Reads only tracked result files; light matplotlib work, runs in seconds.

    python docs/videos/slides/make_figures.py

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "img"
R = ROOT / "results/final"

INK, MUTED, GRID, PAPER = "#121212", "#5f5f5f", "#e4e1da", "#ffffff"
BLUE, RED, GRAY, LIGHT = "#1d6fa5", "#e3120b", "#9a9a9a", "#f3f1ec"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 15, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.15,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER,
})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


def pct_axis(ax, top=100):
    ax.set_ylim(0, top)
    ax.set_yticks(range(0, top + 1, 25))
    ax.set_yticklabels([f"{t}%" for t in range(0, top + 1, 25)])
    ax.tick_params(length=0)


def bar(ax, x, h, w, color, label=None):
    """Bars with a thin surface gap between neighbours."""
    return ax.bar(x, h, w, color=color, label=label, edgecolor=PAPER, linewidth=2)


# --- data -------------------------------------------------------------------
head = pd.read_csv(R / "headline.csv")
tpr = {(r.detector, r.condition): 100 * r["tpr@5%fpr"] for _, r in head.iterrows()}
gen = pd.read_csv(R / "by_generator_clean.csv").set_index("model")
att = pd.read_csv(R / "by_attack.csv").set_index("attack")
amt = pd.read_csv(R / "adapt2026/amount.csv")
rob = pd.read_csv(R / "roberta/comparison.csv").set_index("set")
hf = json.loads((R / "human_fpr.json").read_text())
sc = pd.read_csv(R / "shortcut_check.csv")


def headline():
    dets = [("ours", "Mine\n(ModernBERT + LoRA)"), ("binoculars", "Binoculars\n(no training)"),
            ("rb_gpt2", "RoBERTa\nGPT-2 detector"), ("rb_cgpt", "RoBERTa\nChatGPT detector")]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    w = 0.36
    for i, (k, lab) in enumerate(dets):
        a, b = tpr[(k, "RAID 2023 clean")], tpr[(k, "2026 clean")]
        bar(ax, i - w / 2, a, w, BLUE, "2023 models (RAID)" if i == 0 else None)
        bar(ax, i + w / 2, b, w, RED, "2026 models (my test set)" if i == 0 else None)
        ax.text(i - w / 2, a + 2, f"{a:.0f}%", ha="center", fontsize=14, color=INK)
        ax.text(i + w / 2, b + 2, f"{b:.0f}%", ha="center", fontsize=14, color=INK)
    ax.set_xticks(range(len(dets)), [d[1] for d in dets], fontsize=14, color=INK)
    pct_axis(ax)
    ax.set_ylabel("AI texts caught\n(5% of humans wrongly flagged)", fontsize=13)
    ax.legend(frameon=False, loc="upper right", fontsize=13)
    save(fig, "headline.png")


def per_model():
    rows = [("Phi-4-mini-instruct", "Phi-4-mini (open)"), ("SmolLM3-3B", "SmolLM3 (open)"),
            ("Qwen3.5-4B", "Qwen3.5-4B (open)"), ("claude-haiku-5-5", "Claude Haiku 5.5 (closed)"),
            ("gpt-6-luna", "GPT-6 Luna (closed)")]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    for i, (k, lab) in enumerate(rows):
        v = 100 * gen.loc[k, "ours"]
        c = RED if "closed" in lab else GRAY
        ax.barh(i, v, 0.62, color=c, edgecolor=PAPER, linewidth=2)
        ax.text(v - 1.5, i, f"{v:.0f}%", va="center", ha="right", color=PAPER, fontsize=15, weight="bold")
    ax.set_yticks(range(len(rows)), [r[1] for r in rows], fontsize=15, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)])
    ax.tick_params(length=0)
    ax.set_xlabel("AI texts caught by my detector (2026 models, no disguise)", fontsize=13)
    save(fig, "per_model.png")


def disguises():
    names = {"none": "no disguise", "alternative_spelling": "British spelling", "article_deletion": "drop 'a/the'",
             "upper_lower": "random capitals", "number": "change digits", "insert_paragraphs": "extra paragraphs*",
             "whitespace": "extra spaces*", "zero_width_space": "invisible characters*", "homoglyph": "lookalike letters"}
    order = ["none", "alternative_spelling", "article_deletion", "upper_lower", "number",
             "insert_paragraphs", "whitespace", "zero_width_space", "homoglyph"]
    fig, ax = plt.subplots(figsize=(11, 5.0))
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    for i, k in enumerate(order):
        v = 100 * att.loc[k, "ours"]
        ax.barh(i, v, 0.62, color=INK if k == "none" else (GRAY if k != "homoglyph" else RED),
                edgecolor=PAPER, linewidth=2)
        ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=14)
    ax.set_yticks(range(len(order)), [names[k] for k in order], fontsize=14, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 140); ax.set_xticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)])
    ax.tick_params(length=0)
    ax.set_xlabel("2026 AI texts caught, by disguise  (* undone by text cleaning)", fontsize=13)
    ax.text(103, 8, "← but 70% of disguised\n    human texts flagged too", ha="left", va="center",
            fontsize=12.5, color=RED)
    save(fig, "disguises.png")


def amount():
    x = amt["clean texts added"].tolist()
    pos = list(range(len(x)))
    fig, ax = plt.subplots(figsize=(11, 5.0))
    for col, lab, c, lw in [("Haiku 5.5", "Claude Haiku 5.5", RED, 2), ("GPT-6 Luna", "GPT-6 Luna", BLUE, 2),
                            ("2026 clean", "all 2026 (test half)", INK, 3)]:
        y = 100 * amt[col]
        ax.plot(pos, y, color=c, lw=lw, marker="o", ms=8, mec=PAPER, mew=2)
        dy = {"Claude Haiku 5.5": 1.6, "GPT-6 Luna": -1.6}.get(lab, 0)
        ax.text(pos[0] - 0.08, y.iloc[0] + dy, f"{lab}  {y.iloc[0]:.0f}%", ha="right", va="center", fontsize=13)
    ax.axhline(100 * amt["RAID clean"].iloc[0], color=GRAY, lw=1.5, ls=(0, (4, 3)))
    ax.text(pos[-1], 100 * amt["RAID clean"].iloc[0] - 3, "RAID 2023 (unchanged)", ha="right", fontsize=12, color=MUTED)
    ax.annotate(f"{100 * amt['2026 clean'].iloc[2]:.0f}%", (pos[2], 100 * amt["2026 clean"].iloc[2]),
                (pos[2] + 0.1, 86), fontsize=14, arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.set_xticks(pos, [f"{v:,}" for v in x])
    ax.set_xlim(-1.6, pos[-1] + 0.2)
    ax.set_ylim(60, 101); ax.set_yticks([60, 70, 80, 90, 100], ["60%", "70%", "80%", "90%", "100%"])
    ax.tick_params(length=0)
    ax.set_xlabel("2026 texts added to training (each also in 3 disguised copies)", fontsize=13)
    save(fig, "amount.png")


def shortcut():
    raw = sc[sc["text"] == "raw"].set_index("set")["tpr@5%fpr"]
    nrm = sc[sc["text"] == "normalized"].set_index("set")["tpr@5%fpr"]
    sets = [("RAID 2023 (clean)", "2023 AI texts"), ("RAID-2026 (all models)", "2026 AI texts")]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    w = 0.36
    for i, (k, lab) in enumerate(sets):
        a, b = 100 * raw[k], 100 * nrm[k]
        bar(ax, i - w / 2, a, w, RED, "original text" if i == 0 else None)
        bar(ax, i + w / 2, b, w, GRAY, "after cleaning" if i == 0 else None)
        ax.text(i - w / 2, a + 2, f"{a:.0f}%", ha="center", fontsize=15)
        ax.text(i + w / 2, b + 2, f"{b:.0f}%", ha="center", fontsize=15)
    ax.axhline(5, color=INK, lw=1, ls=(0, (4, 3)))
    ax.text(0.5, 6.5, "chance (5%)", ha="center", fontsize=12, color=MUTED)
    ax.set_xticks(range(2), [s[1] for s in sets], fontsize=15, color=INK)
    pct_axis(ax)
    ax.set_ylabel("caught by a layout-only model", fontsize=13)
    ax.legend(frameon=False, loc="upper right", fontsize=13)
    save(fig, "shortcut.png")


def false_length():
    L = pd.DataFrame(hf["length"])
    labs = ["25", "50", "75", "100", "150", "whole\n(~300+)"]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for lab, c, name in [("human", RED, "human texts wrongly called AI"), ("AI", GRAY, "AI texts caught")]:
        y = 100 * L[L["label"] == lab]["flagged_as_AI"].to_numpy()
        ax.plot(range(6), y, color=c, lw=2.5, marker="o", ms=9, mec=PAPER, mew=2)
        for i, v in enumerate(y):
            if lab == "human" and i < 5:
                ax.text(i + 0.12, v + 3, f"{v:.0f}%", fontsize=14)
        ax.text(5.15, y[-1] + (4 if lab == "human" else 0),
                (f"{y[-1]:.0f}%  " if lab == "human" else "") + name, va="center", fontsize=13, color=INK)
    ax.axvspan(-0.4, 2.5, color=LIGHT, zorder=0)
    ax.text(1.05, 50, "demo refuses\n(< 100 words)", ha="center", fontsize=13, color=MUTED)
    ax.set_xticks(range(6), labs)
    ax.set_xlim(-0.4, 7.4)
    pct_axis(ax)
    ax.set_xlabel("words kept from the start of each RAID test text", fontsize=13)
    save(fig, "false_length.png")


def false_corpora():
    C = pd.DataFrame(hf["corpora"])
    nice = {"emails (Enron, AESLC)": "work emails", "Yelp reviews": "Yelp reviews",
            "WritingPrompts stories": "short stories", "student essays (IvyPanda)": "student essays",
            "tweets": "tweets", "Reddit posts": "Reddit posts"}
    C["name"] = C["corpus"].map(nice)
    C = C.sort_values("flagged_as_AI")
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    rows = [("RAID human test texts", 5.0, None)] + [(r["name"], 100 * r["flagged_as_AI"], r["median_words"]) for _, r in C.iterrows()]
    for i, (n, v, mw) in enumerate(rows):
        ax.barh(i, v, 0.62, color=INK if i == 0 else RED, edgecolor=PAPER, linewidth=2)
        lbl = f"{v:.0f}%" + ("" if mw is None else f"   (median {mw:.0f} words)")
        ax.text(v + 1, i, lbl, va="center", fontsize=13)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=14, color=INK)
    ax.set_xlim(0, 130); ax.set_xticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)])
    ax.tick_params(length=0)
    ax.set_xlabel("human texts called AI (300 per source, same threshold)", fontsize=13)
    save(fig, "false_corpora.png")


def roberta():
    sets = [("RAID clean", "RAID\nclean"), ("RAID attacked", "RAID\ndisguised"), ("2026 clean", "2026\nclean"),
            ("2026 attacked", "2026\ndisguised"), ("2026 claude-haiku-5-5", "Haiku\n5.5"), ("2026 gpt-6-luna", "GPT-6\nLuna")]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    w = 0.38
    for i, (k, lab) in enumerate(sets):
        a, b = 100 * rob.loc[k, "ModernBERT"], 100 * rob.loc[k, "RoBERTa"]
        bar(ax, i - w / 2, a, w, INK, "ModernBERT-base" if i == 0 else None)
        bar(ax, i + w / 2, b, w, GRAY, "RoBERTa-base (same recipe)" if i == 0 else None)
        ax.text(i - w / 2, a + 2, f"{a:.0f}", ha="center", fontsize=13)
        ax.text(i + w / 2, b + 2, f"{b:.0f}", ha="center", fontsize=13)
    ax.set_xticks(range(len(sets)), [s[1] for s in sets], fontsize=13, color=INK)
    pct_axis(ax, 100)
    ax.set_ylim(0, 115)
    ax.set_ylabel("AI texts caught (%)", fontsize=13)
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=13)
    save(fig, "roberta.png")


# --- diagrams ---------------------------------------------------------------
def box(ax, x, y, w, h, text, fc=PAPER, ec=INK, tc=INK, fs=14, lw=1.4, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, weight=weight)


def arrow(ax, a, b, color=INK, lw=1.4):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def pipeline():
    fig, ax = canvas(13.2, 5.2)
    rows = [(4.0, "RAID (2023)\n11 generators", ["split by source", "clean text", "train ModernBERT\n+ LoRA"]),
            (2.4, "RAID-2026\n5 new generators", ["filter + dedupe", "RAID's disguises", "score"]),
            (0.8, "Published detectors\n+ zero-shot", ["run on same\ntexts", "", ""])]
    for y, src, steps in rows:
        box(ax, 0.2, y, 2.3, 1.0, src, fc=LIGHT, ec=LIGHT, fs=13, weight="bold")
        x = 2.5
        for s in steps:
            if not s:
                continue
            arrow(ax, (x, y + 0.5), (x + 0.4, y + 0.5))
            box(ax, x + 0.4, y, 2.1, 1.0, s, fs=12.5)
            x += 2.5
    for y in (4.5, 2.9, 1.3):
        if y == 1.3:  # bottom row: run along, then up into the box
            ax.plot([5.0, 11.0], [1.3, 1.3], color=MUTED, lw=1.4)
            arrow(ax, (11.0, 1.3), (11.0, 2.15), color=MUTED)
        else:
            arrow(ax, (10.0, y), (10.4, 2.9), color=MUTED)
    box(ax, 10.4, 2.15, 2.6, 1.5, "one threshold rule\n5% of humans flagged\n→ share of AI caught",
        fc=INK, ec=INK, tc=PAPER, fs=13)
    ax.text(11.3, 1.95, "→ ensemble, app,\n    browser demo", ha="left", va="top", fontsize=12, color=MUTED)
    save(fig, "pipeline.png")


def lora():
    fig, ax = canvas(12, 5.0)
    ax.text(0.6, 2.5, "x", fontsize=26, ha="center", va="center", style="italic")
    arrow(ax, (0.9, 2.5), (1.6, 3.6)); arrow(ax, (0.9, 2.5), (1.6, 1.2))
    box(ax, 1.6, 2.9, 4.6, 1.4, "W   (frozen, pretrained)\n768 × 768", fc=LIGHT, ec=GRAY, fs=15)
    box(ax, 1.6, 0.6, 1.9, 1.2, "A\n16 × 768", ec=RED, fs=14, lw=2)
    arrow(ax, (3.5, 1.2), (4.3, 1.2), color=RED)
    box(ax, 4.3, 0.6, 1.9, 1.2, "B\n768 × 16\nstarts at 0", ec=RED, fs=13, lw=2)
    ax.text(5.2, 0.25, "trainable", ha="center", fontsize=12, color=RED)
    arrow(ax, (6.2, 3.6), (7.2, 2.7)); arrow(ax, (6.2, 1.2), (7.2, 2.3), color=RED)
    ax.add_patch(plt.Circle((7.5, 2.5), 0.3, fc=PAPER, ec=INK, lw=1.4))
    ax.text(7.5, 2.5, "+", ha="center", va="center", fontsize=20)
    arrow(ax, (7.8, 2.5), (8.5, 2.5))
    ax.text(8.6, 2.5, "h = W x + (α/r) · B A x", fontsize=19, va="center")
    ax.text(8.6, 1.6, "r = 16 on every linear layer\n3.4M trainable (2.3%)\n13 MB adapter vs 600 MB model",
            fontsize=13, va="top", color=MUTED, linespacing=1.5)
    save(fig, "lora.png")


def encoder():
    fig, ax = canvas(12.5, 5.4)
    box(ax, 0.2, 2.2, 1.8, 1.0, "tokens\n(first 256)", fc=LIGHT, ec=LIGHT, fs=13)
    arrow(ax, (2.0, 2.7), (2.6, 2.7))
    ax.add_patch(FancyBboxPatch((2.6, 0.5), 5.6, 4.4, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=PAPER, ec=INK, lw=1.4, ls=(0, (5, 3))))
    ax.text(5.4, 4.6, "× 22 layers", ha="center", fontsize=13, color=MUTED)
    box(ax, 3.0, 3.3, 4.8, 1.0, "self-attention   softmax(q·k / √d) · v\nglobal every 3rd layer, else 128-token window",
        fs=12.5)
    box(ax, 3.0, 1.9, 4.8, 1.0, "rotary positions: q, k rotated by position\n→ score depends on relative distance",
        fc=LIGHT, ec=LIGHT, fs=12.5)
    box(ax, 3.0, 0.8, 4.8, 0.8, "gated feed-forward (GeGLU)", fs=12.5)
    ax.text(5.4, 0.2, "pre-layer-norm + residual around each block", ha="center", fontsize=11, color=MUTED)
    arrow(ax, (8.2, 2.7), (8.8, 2.7))
    box(ax, 8.8, 2.2, 1.5, 1.0, "mean\npool", fs=13)
    arrow(ax, (10.3, 2.7), (10.7, 2.7))
    box(ax, 10.7, 2.2, 1.6, 1.0, "head →\nhuman / AI", fc=INK, ec=INK, tc=PAPER, fs=13)
    save(fig, "encoder.png")


def problem():
    """An essay page with a red '98% AI' stamp."""
    fig, ax = canvas(6, 6.6)
    ax.add_patch(FancyBboxPatch((0.7, 0.3), 4.6, 6.0, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=PAPER, ec=GRID, lw=2))
    ax.text(1.1, 5.7, "The Causes of the First World War", fontsize=13, weight="bold")
    import random
    random.seed(4)
    y = 5.2
    while y > 0.8:
        ax.plot([1.1, 1.1 + random.uniform(3.0, 3.8)], [y, y], color=GRID, lw=5, solid_capstyle="round")
        y -= 0.38
    t = ax.text(3.1, 3.0, "98% AI", fontsize=46, weight="bold", color=RED, rotation=14,
                ha="center", va="center", alpha=0.92,
                bbox=dict(boxstyle="round,pad=0.25", fc=(1, 1, 1, 0.75), ec=RED, lw=4))
    save(fig, "problem.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (headline, per_model, disguises, amount, shortcut, false_length, false_corpora,
              roberta, pipeline, lora, encoder, problem):
        f()
