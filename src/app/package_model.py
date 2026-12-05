"""Copy a trained run into models/detector/ for the demo app.

* model/        LoRA adapter + classification head (PEFT format, a few MB)
* config.json   the run's training configuration (base model, mode, LoRA rank, ...)
* calibration.json  decision threshold = 5% false-positive rate on the
  validation split's human texts (never seen in training, not the test set)

    PYTHONPATH=src python -m app.package_model results/kaggle/main/runs_main/main_r16

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

from raiddet.eval.metrics import threshold_at_fpr

DEST = Path("models/detector")


def main() -> None:
    run = Path(sys.argv[1])
    DEST.mkdir(parents=True, exist_ok=True)
    shutil.copytree(run / "model", DEST / "model", dirs_exist_ok=True)
    cfg = json.loads((run / "config.json").read_text())
    keep = ["model", "mode", "lora_r", "lr", "optim", "wd", "dropout", "epochs", "batch", "max_len",
            "normalize", "seed", "trainable_params", "total_params", "n_train_texts"]
    (DEST / "config.json").write_text(json.dumps({k: cfg[k] for k in keep if k in cfg}, indent=2))
    val = pd.read_parquet(run / "scores_val.parquet")
    human = val.loc[val["label"] == 0, "score"].to_numpy()
    thr = threshold_at_fpr(human, 0.05)
    ai = val.loc[val["label"] == 1, "score"].to_numpy()
    cal = {"threshold": float(thr), "target_fpr": 0.05, "source": f"{run.name}/scores_val.parquet",
           "n_val_human": int(len(human)), "val_tpr_at_threshold": float((ai > thr).mean())}
    (DEST / "calibration.json").write_text(json.dumps(cal, indent=2))
    size = sum(f.stat().st_size for f in (DEST / "model").rglob("*") if f.is_file()) / 1e6
    print(json.dumps(cal, indent=2), f"\nadapter size {size:.1f} MB -> {DEST}")


if __name__ == "__main__":
    main()
