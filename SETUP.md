# Setup

Tested on macOS (Apple M3, 8 GB) with Python 3.13. Everything except model
training and zero-shot scoring runs on the laptop. GPU work ran first on Google
Colab T4 VMs (driven with the
[Google Colab CLI](https://github.com/googlecolab/google-colab-cli)) and, after
Colab's free daily GPU limit was reached, on Kaggle (free T4 x2) driven with the
[Kaggle CLI](https://github.com/Kaggle/kaggle-cli).

**Graders do not need a GPU or any credentials**: the trained detector is in
`models/detector/`, all scores and figures are in `results/`, and the demo app
runs on a laptop CPU.

## 1. Local environment

```bash
git clone https://github.com/Naimy441/CS372_Final_Project_Public.git && cd CS372_Final_Project_Public
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import nltk; nltk.download('punkt_tab')"
export PYTHONPATH=src
```

## 2. Credentials (only needed to regenerate data)

The repository already contains everything generated, so graders can skip
this step. To regenerate:

| What | How |
|---|---|
| GPT-6 Luna | put `OPENAI_API_KEY=...` in `.env` at the repository root (git-ignored) |
| Claude Haiku 5.5 | a logged-in [Claude Code](https://claude.com/claude-code) CLI (`claude` on PATH) |
| Colab GPUs | `.venv/bin/colab sessions` once, then approve the Google sign-in in the browser |
| Kaggle GPUs | a Kaggle account with phone verification (needed for GPU + internet), and an API token in `~/.kaggle/` (Kaggle → Settings → API → Create New Token) |

## 3. Reproduce the pipeline

```bash
# RAID: stream the 11.8 GB train split, keep all human rows + a 6% AI sample (~7 min)
python -m raiddet.data.stream_raid --rate 60
# train / val / test split by source document (80/10/10)
python -m raiddet.data.make_splits

# 2026 test set
python -m raiddet.gen.build_jobs --per-domain 150
python -m raiddet.gen.run --provider claude-haiku-5-5 --workers 6
python -m raiddet.gen.run --provider gpt-6-luna --workers 6
LIMIT=400 bash src/colab/gen_open_models.sh          # Qwen3.5-4B, Phi-4-mini, SmolLM3-3B on a T4
python -m raiddet.gen.clean
python -m raiddet.attacks.apply_attacks
```

## 4. Train and evaluate detectors (GPU)

```bash
python -m raiddet.data.make_upload            # compact splits + eval files -> data/processed/upload/
python src/kaggle/kjob.py data                # private Kaggle dataset from that folder
python src/kaggle/kjob.py push sweeps         # optimizer sweep + seeds | ablations (two GPUs)
python src/kaggle/kjob.py push ablate_ctrl    # control: LoRA on 10k texts with attacks
python src/kaggle/kjob.py push main           # final model (LoRA r16, 120k texts, 2 epochs) | raw-vs-normalized runs
python src/kaggle/kjob.py wait main           # poll, then download to results/kaggle/main/
```

The learning-rate sweep ran on Colab: `STEPS=hp bash src/colab/phase1.sh`.

## 5. Published baselines, evaluation and figures

```bash
python src/kaggle/kjob.py push score2026      # published RoBERTa detectors + 2026 zero-shot (GPU)
# or run the published detectors locally (slow on a laptop):
for f in raid_test gen2026 gen2026_attacked; do
  python -m raiddet.detect.published_detectors --input data/processed/upload/$f.parquet \
      --output results/published/$f.parquet --batch 16
done
python -m raiddet.eval.sweep_report results/sweeps/optim       # per-sweep tables + curves
# copy the Kaggle outputs into the committed result folders
cp results/kaggle/main/runs_main/main_r16/{*.parquet,*.json} results/final/ours/
cp results/kaggle/score2026/{pub,zs}_*.parquet results/final/baselines/
python -m raiddet.eval.final_eval            # headline, breakdowns, ensemble (laptop, ~1 min)
python -m raiddet.eval.main_report           # training curves, raw-vs-normalized, paper reproduction
python -m raiddet.eval.shortcut_check        # surface-feature shortcut check
python notebooks/build_notebooks.py all      # re-executes the notebooks
```

**Paper reproduction** (RAID's published detectors on raw text, as the paper
scored them; `results/published_pilot/`, read by `main_report`):

```bash
python -m raiddet.data.make_score_set --from-sample data/raw/raid_sample.parquet \
    --per-class 1500 --attacks none --out data/processed/score_pilot.parquet
NORMALIZE=0 python -m raiddet.detect.published_detectors \
    --input data/processed/score_pilot.parquet --output results/published_pilot/scores.parquet
python -c "import pandas as pd; a = pd.read_parquet('data/processed/score_pilot.parquet'); \
  a.merge(pd.read_parquet('results/published_pilot/scores.parquet'), on='id') \
   .to_parquet('results/published_pilot/joined.parquet')"
python -m raiddet.eval.report --scores results/published_pilot/joined.parquet \
    --detectors rb_gpt2,rb_cgpt --name published_pilot
```

**Follow-up experiments** (Kaggle; each `push` is followed by `wait <job>`,
which downloads to `results/kaggle/<job>/`):

```bash
python -m raiddet.data.split2026                 # 2026 pool / test halves by title
python -m raiddet.data.make_upload && python src/kaggle/kjob.py data   # re-upload the data
python src/kaggle/kjob.py push adapt2026         # how much 2026 text closes the gap; leave-one-out (GPU)
python src/kaggle/kjob.py push adapt_groups      # open-only vs closed-only 2026 training (GPU)
python src/kaggle/kjob.py push review            # RoBERTa backbone control + second seeds (GPU)
python src/kaggle/kjob.py push windows           # passage sizes for the sentence view
python src/kaggle/kjob.py push humanfpr          # false alarms: short texts, human corpora outside RAID
python src/kaggle/kjob.py push webcheck          # browser runtime and page script vs Python (CPU)
# copy scores (not weights) into results/final/adapt2026/<run>/ and results/final/roberta/, then:
python -m raiddet.eval.adapt_report              # amount, leave-one-out, open vs closed, folding
python -m raiddet.eval.backbone_report           # ModernBERT vs RoBERTa with paired bootstrap CIs
```

## 6. Demo apps

```bash
# full-precision Gradio app (CPU), uses models/detector/
python -m app.package_model results/kaggle/main/runs_main/main_r16   # adapter + calibrated threshold
python -m app.app                                                    # http://127.0.0.1:7860

# in-browser version (free static Hugging Face Space)
python src/kaggle/kjob.py push export     # merge LoRA, ONNX export, quantization candidates, agreement check (CPU)
python src/kaggle/kjob.py wait export
mkdir -p models/web && cp -r results/kaggle/export/web_model/* models/web/
cp results/kaggle/export/web_model_check.json results/final/
hf auth login                             # once, with a write token
python -m app.deploy_space                # uploads src/web/ + models/web/ to the Space
```

The browser ONNX file (`onnx/model_int8.onnx`, ~280 MB) is above GitHub's file limit, so it is not in
the repository; it is served by the Space and rebuilt by the `export` job.

## Troubleshooting

* **Colab CLI asks to sign in on every command** (`Could not save the OAuth
  token to the OS keyring`): harmless; each command re-authenticates through
  the browser. Commands still succeed.
* **`colab exec` "Connection was lost"**: long calls can drop their
  websocket. My scripts (`src/colab/*.sh`) therefore start jobs with `nohup`
  on the VM and only poll with short calls; just re-run a script to resume.
* **Colab "Service Unavailable" when creating a GPU session**: the free tier's
  daily GPU allowance is used up; use the Kaggle path above or wait a day.
* **Colab upload fails with HTTP 400/500**: files over ~100 MB are rejected;
  `make_upload` writes compressed, split copies for this reason.
* **Kaggle job names**: Kaggle turns `_` into `-` in notebook names
  (`raiddet-ablate-ctrl`); `kjob.py` handles this.
* **Disk space**: the full RAID train file is 11.8 GB; `stream_raid` never
  stores it, and the kept sample is ~0.5 GB.
