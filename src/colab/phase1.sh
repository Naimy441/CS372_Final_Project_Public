#!/usr/bin/env bash
# GPU phase 1 (runs after generation frees the GPU):
#   1. zero-shot pilot: perplexity + Binoculars on RAID test vs RAID-2026
#   2. hyperparameter sweep, optimizer comparison and ablations (20k-text subsets)
# Each step is its own Colab VM via run_job.sh; results land in results/.
#   STEPS="hp optim ablate" bash src/colab/phase1.sh   # skip the zero-shot pilot
# AI-assisted: written with Claude Code (see ATTRIBUTION.md).
set -uo pipefail
cd "$(dirname "$0")/../.."
STEPS="${STEPS:-zs hp optim ablate}"

# compact upload copies (Colab rejected the 142 MB training file)
PYTHONPATH=src .venv/bin/python -m raiddet.data.make_upload || exit 1
U=data/processed/upload
UP_TRAIN="$U/raid_train_0.parquet:/content/raid_train_0.parquet $U/raid_train_1.parquet:/content/raid_train_1.parquet $U/raid_val.parquet:/content/raid_val.parquet $U/raid_test.parquet:/content/raid_test.parquet src/raiddet/detect/finetune.py:/content/finetune.py"

for step in $STEPS; do
  if [ "$step" = zs ]; then
    SESSION=zs bash src/colab/run_job.sh src/raiddet/detect/zeroshot.py \
      "data/processed/score_pilot.parquet:/content/score_in.parquet" \
      "/content/score_out.parquet:results/zeroshot_pilot/scores.parquet" BATCH=4 MAX_TOKENS=512
  else
    SESSION="sw$step" bash src/colab/run_job.sh src/raiddet/detect/sweep.py "$UP_TRAIN" \
      "/content/runs.zip:results/sweeps/$step.zip" "SWEEP=$step"
  fi
done
