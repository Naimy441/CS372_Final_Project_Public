"""Run several fine-tuning configurations back to back in one Colab VM.

Each entry of a sweep is a set of env-var overrides for ``finetune.py``; all
runs share the uploaded data, and each writes to /content/runs/<name>/.
Zipped results are left at /content/runs.zip for download.

Sweeps (choose with SWEEP=...):
  hp       learning-rate x LoRA-rank grid on a 20k subset   (hyperparameter tuning)
  optim    AdamW vs Adam vs SGD on the same subset          (optimizer comparison)
  ablate   frozen encoder vs LoRA vs full fine-tune, and training with vs
           without attacked texts                           (ablation study)
  seeds    best sweep config with two more random seeds  (variance)
  main     the chosen configuration on the full 120k training set
  smoke    two tiny runs to check the pipeline end to end

Usage on the VM (via src/colab/run_job.sh):
    SWEEP=hp python sweep.py

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SUB = {"TRAIN_N": "20000", "EPOCHS": "1", "EVAL_EVERY": "150", "VAL_N": "3000",
       "NORMALIZE": "0"}  # hp/optim/ablate/seeds ran on raw text, before the shortcut check
EVAL_FILES = os.environ.get("EVAL_FILES", "")

SWEEPS = {
    "smoke": {
        "smoke_lora": {"TRAIN_N": "512", "EPOCHS": "1", "EVAL_EVERY": "8", "VAL_N": "256"},
        "smoke_frozen": {"MODE": "frozen", "LR": "1e-3", "TRAIN_N": "512", "EPOCHS": "1",
                         "EVAL_EVERY": "8", "VAL_N": "256"},
    },
    "hp": {
        "lr1e-4_r16": {**SUB, "LR": "1e-4", "LORA_R": "16"},
        "lr3e-4_r16": {**SUB, "LR": "3e-4", "LORA_R": "16"},
        "lr1e-3_r16": {**SUB, "LR": "1e-3", "LORA_R": "16"},
        "lr3e-4_r4": {**SUB, "LR": "3e-4", "LORA_R": "4"},
        "lr3e-4_r64": {**SUB, "LR": "3e-4", "LORA_R": "64"},
    },
    "optim": {
        "adamw": {**SUB, "OPTIM": "adamw", "LR": "3e-4"},
        "adam": {**SUB, "OPTIM": "adam", "LR": "3e-4"},
        "sgd": {**SUB, "OPTIM": "sgd", "LR": "3e-2"},
    },
    "ablate": {
        "frozen": {**SUB, "MODE": "frozen", "LR": "1e-3"},
        "lora": {**SUB, "MODE": "lora", "LR": "3e-4"},
        "full": {**SUB, "MODE": "full", "LR": "3e-5"},
        "lora_no_attacks": {**SUB, "MODE": "lora", "LR": "3e-4", "TRAIN_ATTACKS": "none"},
    },
    # control for lora_no_attacks, which only has 10,071 clean training texts:
    # same size, attacked texts allowed
    "ablate_ctrl": {
        "lora_10k": {**SUB, "MODE": "lora", "LR": "3e-4", "TRAIN_N": "10071"},
    },
    # the chosen sweep configuration again with two more seeds (seed 372 = ablate/lora)
    "seeds": {
        "lora_seed1": {**SUB, "MODE": "lora", "LR": "3e-4", "SEED": "1"},
        "lora_seed2": {**SUB, "MODE": "lora", "LR": "3e-4", "SEED": "2"},
    },
    # shortcut check: identical runs on raw vs normalized text, each scored on both
    "norm": {
        "lora_raw": {**SUB, "MODE": "lora", "LR": "3e-4", "EVAL_BOTH": "1", "EVAL_FILES": EVAL_FILES},
        "lora_norm": {**SUB, "MODE": "lora", "LR": "3e-4", "NORMALIZE": "1", "EVAL_BOTH": "1",
                      "EVAL_FILES": EVAL_FILES},
    },
    "main": {
        os.environ.get("MAIN_NAME", "main"): {"MODE": os.environ.get("MAIN_MODE", "lora"), "LR": os.environ.get("MAIN_LR", "3e-4"),
                 "LORA_R": os.environ.get("MAIN_R", "16"), "EPOCHS": "2", "EVAL_EVERY": "500",
                 "VAL_N": "4000", "EVAL_FILES": EVAL_FILES,
                 "NORMALIZE": "1", "EVAL_BOTH": "1"},
    },
}


def main() -> None:
    sweep = os.environ.get("SWEEP", "smoke")
    runs = SWEEPS[sweep]
    only = os.environ.get("ONLY")
    if only:
        runs = {k: v for k, v in runs.items() if k in only.split(",")}
    # Colab: /content/runs; Kaggle sets RUNS_DIR=/kaggle/working/runs_<job>
    root = Path(os.environ.get("RUNS_DIR", "/content/runs"))
    root.mkdir(parents=True, exist_ok=True)
    finetune = Path(__file__).with_name("finetune.py")
    status = {}
    for name, overrides in runs.items():
        out = root / name
        if (out / "summary.json").exists():
            print(f"[sweep] skip {name} (done)", flush=True)
            status[name] = "done-before"
            continue
        env = {**os.environ, **overrides, "OUT": str(out)}
        t0 = time.time()
        print(f"[sweep] start {name}: {json.dumps(overrides)}", flush=True)
        rc = subprocess.call([sys.executable, str(finetune)], env=env)
        status[name] = f"rc={rc} {time.time() - t0:.0f}s"
        print(f"[sweep] end {name}: {status[name]}", flush=True)
    (root / "sweep_status.json").write_text(json.dumps(status, indent=2))
    # weights of non-main runs are not needed locally; keep downloads small
    for d in root.iterdir():
        if d.is_dir() and not d.name.startswith("main"):
            shutil.rmtree(d / "model", ignore_errors=True)
    if not os.environ.get("NO_ZIP"):
        shutil.make_archive(str(root), "zip", root)
    print("[sweep] all done", flush=True)
    if any(not s.startswith(("rc=0", "done")) for s in status.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
