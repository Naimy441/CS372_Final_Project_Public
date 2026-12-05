"""Detection metrics, following RAID's protocol.

Convention everywhere in this project: a detector outputs a score where
**higher means more likely AI**. (Zero-shot scores like perplexity, where low
means AI, are negated before they reach these functions.)

RAID's headline metric is *accuracy at a fixed false-positive rate*: pick the
threshold so that at most 5% of human texts are flagged, then report the share
of AI texts caught (TPR). Choosing the threshold on human texts only mirrors
how the detector would be deployed - you can't tune it on unseen AI models.

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def threshold_at_fpr(human_scores: np.ndarray, fpr: float = 0.05) -> float:
    """Smallest threshold that flags at most `fpr` of the human texts."""
    return float(np.quantile(np.asarray(human_scores), 1 - fpr, method="higher"))


def tpr_at_threshold(ai_scores: np.ndarray, thr: float) -> float:
    return float((np.asarray(ai_scores) > thr).mean())


def detection_report(scores: np.ndarray, labels: np.ndarray, thr: float | None = None,
                     fpr: float = 0.05) -> dict:
    """AUROC, TPR at the FPR threshold, realised FPR, and F1 at that threshold.

    If `thr` is None it is set from the human texts in this same set; pass a
    threshold calibrated on validation data to get an honest test estimate.
    """
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    human, ai = scores[labels == 0], scores[labels == 1]
    if thr is None:
        thr = threshold_at_fpr(human, fpr)
    pred = (scores > thr).astype(int)
    out = {
        "n_human": int(len(human)), "n_ai": int(len(ai)),
        "threshold": thr,
        f"tpr@{int(fpr * 100)}%fpr": tpr_at_threshold(ai, thr) if len(ai) else float("nan"),
        "realised_fpr": float((human > thr).mean()) if len(human) else float("nan"),
        "f1": float(f1_score(labels, pred)) if len(ai) and len(human) else float("nan"),
    }
    if len(ai) and len(human):
        out["auroc"] = float(roc_auc_score(labels, scores))
    return out
