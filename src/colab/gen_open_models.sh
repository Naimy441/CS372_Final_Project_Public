#!/usr/bin/env bash
# Generate the open-weight part of the 2026 test set on one Colab T4 VM.
#   LIMIT=48 bash src/colab/gen_open_models.sh     # pilot
#   bash src/colab/gen_open_models.sh              # full run (resumes)
#
# Long `colab exec` calls sometimes lose their websocket, so the generation
# runs as a nohup background job *on the VM*; this script only uploads files,
# starts the job, polls its log with short calls, downloads results, and
# always stops the VM at the end.
# AI-assisted: written with Claude Code (see ATTRIBUTION.md).
set -uo pipefail
cd "$(dirname "$0")/../.."

C=".venv/bin/colab"
S="${SESSION:-gen2026}"
GPU="${GPU:-T4}"
MODELS="${MODELS:-Qwen/Qwen3.5-4B microsoft/Phi-4-mini-instruct HuggingFaceTB/SmolLM3-3B}"
LIMIT="${LIMIT:-}"
POLL="${POLL:-60}"

# hard wall-clock limit (macOS has no `timeout`): tlimit SECONDS cmd...
tlimit() { perl -e 'alarm shift; exec @ARGV' "$@"; }
retry() { for i in 1 2 3 4 5; do "$@" && return 0; echo "[retry $i] $*"; sleep 15; done; return 1; }
vm() { echo "$1" | retry $C exec -s "$S" --timeout 600; }

$C new -s "$S" --gpu "$GPU" || exit 1
trap 'echo "[stop] stopping $S"; $C stop -s "$S"' EXIT

retry $C upload -s "$S" data/jobs/jobs_2026.parquet /content/jobs_2026.parquet
retry $C upload -s "$S" src/raiddet/gen/hf_generate.py /content/hf_generate.py
for m in $MODELS; do  # resume: push back partial outputs already on the laptop
  short="$(basename "$m")"
  [ -f "data/generated/$short.jsonl" ] && retry $C upload -s "$S" "data/generated/$short.jsonl" "/content/$short.jsonl"
done
vm '!pip -q install -U transformers accelerate 2>&1 | tail -2'

# one background job that runs every model in turn, then writes a marker
cat > /tmp/run_all_$$.sh <<EOF
cd /content
for m in $MODELS; do
  HF_MODEL=\$m LIMIT=$LIMIT python hf_generate.py >> /content/gen.log 2>&1 || echo "FAILED \$m" >> /content/gen.log
done
echo ALL_DONE >> /content/gen.log
EOF
retry $C upload -s "$S" /tmp/run_all_$$.sh /content/run_all.sh
rm -f /tmp/run_all_$$.sh
vm '!nohup bash /content/run_all.sh > /dev/null 2>&1 &'
echo "[start] generation job started on VM"

while true; do
  sleep "$POLL"
  out="$(echo '!tail -n 3 /content/gen.log' | tlimit 180 $C exec -s "$S" --timeout 120 2>/dev/null)" || { echo "[poll] exec failed, retrying"; continue; }
  echo "$out" | tail -n 2
  echo "$out" | grep -q ALL_DONE && break
done

for m in $MODELS; do
  short="$(basename "$m")"
  retry $C download -s "$S" "/content/$short.jsonl" "data/generated/$short.jsonl"
done
retry $C download -s "$S" /content/gen.log "logs/colab_gen_vm.log"
echo "[done] outputs in data/generated/"
