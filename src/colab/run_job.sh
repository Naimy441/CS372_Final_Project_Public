#!/usr/bin/env bash
# Run one Python script on a Colab GPU as a VM-side background job.
#
#   bash src/colab/run_job.sh SCRIPT "local:remote ..." "remote:local ..." [ENV=VAL ...]
#
# Example:
#   bash src/colab/run_job.sh src/raiddet/detect/zeroshot.py \
#     "data/processed/score_in.parquet:/content/score_in.parquet" \
#     "/content/score_out.parquet:results/zeroshot/score_out.parquet" BATCH=16
#
# Uploads the script and inputs, pip-installs transformers/accelerate/peft,
# runs `python SCRIPT` with nohup (so a dropped websocket can't kill it),
# polls the log, downloads outputs, and always stops the VM.
# AI-assisted: written with Claude Code (see ATTRIBUTION.md).
set -uo pipefail
cd "$(dirname "$0")/../.."

SCRIPT="$1"; UPLOADS="$2"; DOWNLOADS="$3"; shift 3
ENVS="$*"
C=".venv/bin/colab"
S="${SESSION:-job$$}"
GPU="${GPU:-T4}"
POLL="${POLL:-60}"
PIP="${PIP:-transformers accelerate peft scikit-learn}"

# hard wall-clock limit (macOS has no `timeout`): tlimit SECONDS cmd...
tlimit() { perl -e 'alarm shift; exec @ARGV' "$@"; }
retry() { for i in 1 2 3 4 5; do "$@" && return 0; echo "[retry $i] $*"; sleep 15; done; return 1; }
vm() { echo "$1" | retry $C exec -s "$S" --timeout 600; }

$C new -s "$S" --gpu "$GPU" || exit 1
trap 'echo "[stop] stopping $S"; $C stop -s "$S"' EXIT

retry $C upload -s "$S" "$SCRIPT" "/content/job.py"
for pair in $UPLOADS; do retry $C upload -s "$S" "${pair%%:*}" "${pair#*:}" || { echo "[upload] failed: ${pair%%:*}"; exit 1; }; done
vm "!pip -q install -U $PIP 2>&1 | tail -2"

printf 'cd /content\n%s python job.py > /content/job.log 2>&1; echo "EXIT $?" >> /content/job.log\n' "$ENVS" > /tmp/job_$$.sh
retry $C upload -s "$S" /tmp/job_$$.sh /content/job.sh
rm -f /tmp/job_$$.sh
vm '!nohup bash /content/job.sh > /dev/null 2>&1 &'
echo "[start] $SCRIPT started on $S"

while true; do
  sleep "$POLL"
  out="$(echo '!tail -n 3 /content/job.log' | tlimit 180 $C exec -s "$S" --timeout 120 2>/dev/null)" || { echo "[poll] exec failed, retrying"; continue; }
  echo "$out" | tail -n 2
  echo "$out" | grep -qE "^EXIT [0-9]+" && break
done

for pair in $DOWNLOADS; do
  mkdir -p "$(dirname "${pair#*:}")"
  retry $C download -s "$S" "${pair%%:*}" "${pair#*:}"
done
mkdir -p logs && retry $C download -s "$S" /content/job.log "logs/${S}_vm.log"
grep -q "^EXIT 0" "logs/${S}_vm.log" && echo "[done] ok" || { echo "[done] job failed"; exit 1; }
