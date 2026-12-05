"""Text normalization applied before any detector sees a text.

Why: a classifier given only *formatting* features (line breaks, spacing,
quote and dash characters; no words) caught 77% of RAID AI texts and 66% of
RAID-2026 texts at 5% FPR, because RAID's human texts were scraped from the
web with their own layout (hard-wrapped arXiv abstracts, stray spaces, ASCII
quotes) while AI text has clean paragraphs. That is a property of how the data
was collected, not of who wrote it. After this normalization the same
formatting-only classifier drops to 20% / 9% (chance is 5%), see
``notebooks/03_error_analysis.ipynb`` and ``results/final/shortcut_check.csv``.

normalize():
* remove zero-width characters,
* map typographic quotes, dashes and ellipses to ASCII,
* collapse every run of whitespace (spaces, tabs, newlines) to one space.

fold_confusables() (optional, ``fold=True`` / CONFUSABLES=1): map Cyrillic and
Greek letters that look identical to Latin ones (а->a, Ο->O, ...) back to
Latin inside Latin-script text. RAID's homoglyph attack makes these swaps;
before folding, the detector flagged 70% of *human* homoglyph texts (unusual
tokens push scores up). A word is folded only if every non-ASCII letter in it
is a lookalike, and only when the text as a whole is Latin script, so real
Russian or Greek words are left alone. Like the whitespace step this is an
input-canonicalization defence, reported separately from model robustness; it
was added after the main results, so they were computed without it.

Side effect, reported in the evaluation: three RAID attacks are formatting
attacks (whitespace, insert_paragraphs, zero_width_space), and this step
undoes them - a legitimate input-canonicalization defence, but those attacks
then say nothing about the model itself.

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import os
import re

ZERO_WIDTH = re.compile("[​‌‍⁠﻿]")
WHITESPACE = re.compile(r"\s+")
ASCII_PUNCT = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'",
                             "’": "'", "‚": "'", "—": "-", "–": "-",
                             "−": "-", "…": "..."})

# Unicode-confusable lookalikes of Latin letters (Cyrillic, Greek): same glyph, different code point
CONFUSABLES = {
    # Cyrillic lowercase / uppercase
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j",
    "ѕ": "s", "ԁ": "d", "һ": "h", "ԛ": "q", "ԝ": "w", "ӏ": "l",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C",
    "Т": "T", "Х": "X", "І": "I", "Ј": "J", "Ѕ": "S", "Ү": "Y", "Ԝ": "W",
    # Greek uppercase / lowercase omicron
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X", "ο": "o",
}
FOLD = str.maketrans(CONFUSABLES)
WORD = re.compile(r"\w+")


def _latin_like(c: str) -> bool:
    return c.isascii() or c in CONFUSABLES or not c.isalpha()


def fold_confusables(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    if not letters or sum(c.isascii() or c in CONFUSABLES for c in letters) < 0.9 * len(letters):
        return text  # not Latin-script text: leave it as written
    return WORD.sub(lambda m: m[0].translate(FOLD) if all(map(_latin_like, m[0])) else m[0], text)


def normalize(text: str, fold: bool | None = None) -> str:
    """fold=None follows CONFUSABLES (default off, as in the main results)."""
    out = WHITESPACE.sub(" ", ZERO_WIDTH.sub("", text).translate(ASCII_PUNCT)).strip()
    if fold if fold is not None else os.environ.get("CONFUSABLES", "0") == "1":
        out = fold_confusables(out)
    return out


def enabled() -> bool:
    """NORMALIZE=0 reproduces the early runs on raw text (hp/optim/ablate sweeps)."""
    return os.environ.get("NORMALIZE", "1") != "0"


def maybe_normalize(texts: list[str]) -> list[str]:
    return [normalize(t) for t in texts] if enabled() else list(texts)
