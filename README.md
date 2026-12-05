# RAID-2026: Do AI-Text Detectors Trained on 2023 Models Still Work in 2026?

I fine-tune a ModernBERT + LoRA detector on the RAID benchmark (ACL 2024; text
from 11 language models, GPT-2 to GPT-4, released up to 2023) and test it, along with published and zero-shot
detectors, on **RAID-2026**, a new test set I generated from five current models
(Claude Haiku 5.5, GPT-6 Luna, Qwen3.5-4B, Phi-4-mini, SmolLM3) using RAID's own
prompts. A Gradio app and an in-browser demo score any pasted text of 100+
words and, for longer texts, highlight the passages that look machine-written.

## What it Does

AI-text detectors are used by teachers, platforms and moderators, but they are
trained and tested on older models. This project measures how well they transfer
to the models people use today. It (1) builds RAID-2026, 3,466 texts from five
2026 models across RAID's 8 domains, plus 27,728 adversarially attacked copies;
(2) trains a detector on 120k RAID texts by fine-tuning ModernBERT-base with LoRA;
(3) compares it under one rule (the share of AI texts caught when only 5% of human
texts are wrongly flagged) against two published detectors from the RAID paper
and two zero-shot methods (Binoculars, perplexity), on 2023 and 2026 text, clean
and attacked; (4) finds and removes a formatting shortcut in the benchmark
(scraped human text keeps its line breaks, AI text does not) that inflated every
detector; (5) measures how much 2026 text closes the gap (about 250 texts
from the five 2026 models), and fixes a lookalike-letter attack that made
the detector flag human text; and (6) measures false alarms on human writing
outside RAID, which turn out to be the detector's biggest weakness. The result
is a deployable detector and an honest picture of what transfers and what
does not.

## Quick Start

**Try it in the browser:** [RAID-2026 detector on Hugging Face Spaces](https://huggingface.co/spaces/AbdullahNaim/raid-2026-detector)
(runs locally in your browser; the first visit downloads the ~280 MB model).

No GPU, API key or dataset download is needed to run the demo or re-run the evaluation (the app
downloads the ~600 MB ModernBERT-base base model from the Hugging Face Hub on first run).

```bash
git clone https://github.com/Naimy441/CS372_Final_Project_Public.git && cd CS372_Final_Project_Public
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src

python -m app.app                  # full-precision demo app at http://127.0.0.1:7860 (CPU)
python -m raiddet.eval.final_eval  # re-computes the headline tables and figures in results/final/
python -m raiddet.eval.main_report # training curves, raw-vs-normalized table, paper reproduction
```

Training, data generation and the GPU jobs are described step by step in
[SETUP.md](SETUP.md). The analysis is in [`notebooks/`](notebooks/):
`01_data` (datasets, splits, leakage checks), `02_results` (sweeps, final model,
comparisons), `03_error_analysis` (failure cases, attacks, domains, length).

<!-- screenshot -->

## Video Links

- **Project demo (3–5 min):** _link added after recording_ — [`videos/`](videos/)
- **Technical walkthrough (5–10 min):** _link added after recording_ — [`videos/`](videos/)

## Evaluation

All numbers are **TPR at 5% FPR**, RAID's headline metric: the share of AI
texts flagged when the threshold is set so that only 5% of human texts are
wrongly flagged. Each detector's threshold is set once, on clean RAID-test
human texts, and applied everywhere. All detectors see the same normalized text
(see *formatting shortcut* below). Brackets are 95% bootstrap intervals.
Reproduce every table with `python -m raiddet.eval.final_eval` and
`python -m raiddet.eval.main_report`; details are in
[`notebooks/02_results`](notebooks/02_results.ipynb) and
[`03_error_analysis`](notebooks/03_error_analysis.ipynb).

### Headline: 2023-trained detectors on 2026 models

| Detector | RAID 2023 clean | RAID 2023 attacked | **RAID-2026 clean** | RAID-2026 attacked |
|---|---|---|---|---|
| **Mine** (ModernBERT + LoRA) | **97.9** [97.4–98.4] | **96.9** | **77.4** [75.8–78.8] | **78.7** |
| Ensemble (mine + Binoculars + perplexity) | 98.2 | 96.7 | 78.2 | 77.3 |
| Binoculars (zero-shot) | 62.0 | 48.7 | 27.9 | 19.4 |
| Perplexity (zero-shot) | 47.2 | 33.2 | 14.6 | 11.2 |
| RoBERTa GPT-2 detector (RAID paper) | 54.1 | 43.6 | 15.1 | 11.4 |
| RoBERTa ChatGPT detector (RAID paper) | 39.0 | 31.4 | 16.9 | 12.3 |

*Read this table with four caveats.* (1) Mine is the only detector trained on
RAID: the published detectors were trained on GPT-2 output and ChatGPT
answers, and the zero-shot methods are not trained at all, so on RAID 2023
my lead is largely in-domain training (a RoBERTa trained exactly like mine
separates the two effects, see *Comparison with the RAID paper*). On 2026
text no detector has seen the generators, which is the fair comparison.
(2) My detector's 2026 *attacked* score is above its clean score only because
homoglyph attacks inflate it; with the lookalike fix below it is 76.4.
(3) 62 of the 3,466 2026 texts (1.8%, mostly Claude Haiku Wikipedia
articles) turned out to be fill-in templates ("born on July [insert day]")
that the cleaning missed. Mine flags all of them; without them its 2026 clean
TPR is 76.9% and Haiku's 67.4% ([details](docs/gen2026_dataset.md)).
(4) The 5% false-positive rate holds only for human text like RAID's:
document-length writing in its eight domains. On short texts and on other
kinds of human writing (emails, essays, tweets) my detector flags far more,
21–99% (see *False alarms on human writing outside RAID*).

![headline](results/final/headline.png)

**Answer to the project question: partly** — and the gap is cheap to close
(see *Closing the gap* below: ~250 texts from the 2026 models restore
RAID-level detection). **In detail:** Every detector loses ground on
2026 text, but by very different amounts. The two published detectors and the
zero-shot methods fall to 11–28% (random flagging would give 5%). My
detector, fine-tuned on all of RAID, still catches 77%, ahead of the best
baseline by 36 points on RAID and 50 points on RAID-2026. That baseline,
Binoculars, is weaker here than in the RAID paper (62.0% on RAID against the
paper's 79.6%) because I ran it with the small Qwen2.5-1.5B observer/performer
pair that fits a free T4, not the paper's Falcon-7B pair; the margin over a
full-size Binoculars would be smaller. The loss is
concentrated in the two closed models:

| 2026 generator | Mine | Binoculars | RoBERTa GPT-2 |
|---|---|---|---|
| Phi-4-mini-instruct | 99.5 | 29.0 | 40.7 |
| SmolLM3-3B | 99.5 | 35.2 | 46.2 |
| Qwen3.5-4B | 95.5 | 20.9 | 16.8 |
| Claude Haiku 5.5 | **68.9** | 36.3 | 5.1 |
| GPT-6 Luna | **64.0** | 19.0 | 4.7 |

The small open models are caught as reliably as RAID's 2023 models (85–100%,
see `results/final/by_generator_clean.csv`). Claude Haiku 5.5 and GPT-6 Luna
account for 97% of the misses. The drift is not "2023 vs 2026" as such: the
same detector catches RAID's 2023 closed chat models, ChatGPT and GPT-4, at
100% and 98.7%, but their 2026 successors at 64–69%, while 2026's small open
models stay easy. Decoding is confounded with this (the closed models could
only be sampled with API defaults), but the open models sampled at
temperature 1 without a repetition penalty, the closest setting, are still
caught 84–98%. Poetry is the hardest 2026 domain
(46%) and recipes the easiest (98%). AUROC, the third metric alongside
TPR@5%FPR and the realised FPR, gives the same ranking (mine 0.941 on 2026
clean; Binoculars 0.668; RoBERTa GPT-2 0.585).

### A formatting shortcut in the benchmark

My first detector looked almost perfect on 2026 text, so I checked whether
the task can be solved without reading words. A logistic regression on 14
surface features (line breaks, spacing, quote characters, ...) catches **77%**
of RAID AI texts and **66%** of 2026 texts on raw text: scraped human text
keeps its line wraps, generated text does not. After normalization (collapse
whitespace, ASCII quotes and dashes, strip zero-width characters;
[`textnorm.py`](src/raiddet/detect/textnorm.py)) the same model gets 20% / 9%,
near the 5% chance level ([`shortcut_check.py`](src/raiddet/eval/shortcut_check.py)).
Applied to the detector itself (two LoRA runs on 20k texts, identical except
for the training text):

| Trained on → scored on | RAID 2023 | RAID-2026 | Claude Haiku 5.5 | GPT-6 Luna |
|---|---|---|---|---|
| raw → raw | 98.7 | **94.9** | 92.3 | 94.7 |
| raw → normalized | 79.3 | **41.0** | 22.0 | 16.5 |
| normalized → normalized | 93.9 | 57.0 | 40.3 | 35.5 |
| normalized → raw | 91.9 | 51.8 | 32.1 | 32.2 |

Most of the raw-trained model's success on the new closed models was layout.
The normalized model barely changes when given raw text, so it reads the
words. Every detector, the app and the browser demo therefore use normalized
text, and the final model was retrained on it. Going from 20k texts for one
epoch to 120k texts for two then lifts 2026 TPR from 57.0% to 77.4%.

### Attacks and failure cases

| Attack (8 of RAID's 11 reproduced on 2026 text) | 2026 caught | RAID caught | RAID human texts flagged |
|---|---|---|---|
| none | 77.4 | 97.9 | 5.0 |
| alternative spelling | 75.3 | 97.1 | 4.3 |
| article deletion | 74.0 | 97.3 | 4.0 |
| upper/lower swap | 75.6 | 97.4 | 4.6 |
| number swap | 77.1 | 97.0 | 5.2 |
| **homoglyph** | 95.5 | 97.6 | **70.0** |
| whitespace / insert paragraphs / zero-width space | 77.4 | 97.4–98.1 | 4.8 |

* Most attacks cost 0–3.4 points. The three formatting attacks are undone by
  normalization, so their rows measure the normalizer, not the model.
* **Homoglyphs are a false success.** Lookalike Cyrillic/Greek letters break
  words into rare tokens and push every score up. 70% of homoglyph-attacked
  human texts are flagged, and the ranking degrades (AUROC 0.995 → 0.86). It
  is not a label shortcut: training has as many attacked human texts as AI
  ones. **Fix:** `textnorm.fold_confusables` maps lookalike letters back to
  Latin inside Latin-script text (real Russian or Greek words are left
  alone; 1 of 4,242 clean RAID texts changes). With the same model, flagged
  homoglyph human texts drop from 70.0% to 4.8%, flagged attacked human texts
  overall from 11.7% to 5.7%, and 2026 homoglyph TPR settles at 77.3%, the
  same as clean text, which shows the old 95.5% was the artifact
  (`results/final/adapt2026/homoglyph.csv`). The app and the browser demo
  use it; the headline tables above are without it, as first measured.
* Paraphrased human texts (RAID only) are flagged 19% of the time.
* The highest-scoring false positives are arXiv abstracts and a Chinese,
  emoji-heavy Reddit post, which lies outside the English training data. Missed
  AI texts include a GPT-6 Luna Wikipedia article with LaTeX formulas and a
  Claude Haiku scientific abstract.

### Closing the gap: how much 2026 text does it take?

The final model never saw 2026 text. To measure what it would take, I split
RAID-2026 in half **by title** (no test title, in any model's version, is
trained on), continued training the final model for one epoch on 24k texts
that include *k* clean 2026 texts (+3 attacked copies each, balanced with as
many extra RAID human texts), and scored the held-out half
(`src/raiddet/data/split2026.py`, `JOBS["adapt2026"]` in `src/kaggle/kjob.py`,
`src/raiddet/eval/adapt_report.py`). Every run has the same size, so the
k = 0 run is the "more training, no 2026 text" control. Thresholds use only
RAID human texts whose titles were never trained on (806 texts). The extra
epoch, lookalike folding and the smaller threshold set put the k = 0 run at
79.2% on the test half, against 76.4% for the unchanged final model on the
same half and thresholds; all comparisons below are against k = 0.

| 2026 texts added | 2026 test half | Haiku 5.5 | GPT-6 Luna | RAID 2023 clean |
|---|---|---|---|---|
| 0 | 79.2 | 69.6 | 68.5 | 97.9 |
| 100 | 92.3 | 87.7 | 89.6 | 97.7 |
| 250 | 96.8 | 94.2 | 96.3 | 97.8 |
| 500 | 97.6 | 96.4 | 96.8 | 97.8 |
| all 1,704 | **99.3** (99.3, 99.4) | 99.2 | 99.2 | 97.6 |

(Mean of two seeds, each with its own random draw of texts; for all 1,704 the two seeds' values are in brackets,
and each seed's 95% bootstrap interval is within ±0.6 points; `results/final/adapt2026/amount.csv`.)

![amount](results/final/adapt2026/amount.png)

**Which 2026 text matters?** Leaving each generator out of the 2026 pool, and
training on the open or the closed models only (mean of two seeds; the two
seeds' values in brackets):

| 2026 training texts from | Haiku 5.5 | GPT-6 Luna | open models (avg) |
|---|---|---|---|
| none | 69.6 | 68.5 | 98.7 |
| all but the tested model (leave-one-out) | 96.8 (97.3, 96.4) | 97.3 (97.7, 96.9) | 99.3 |
| open models only (Phi, Qwen, SmolLM3) | 69.4 (68.3, 70.5) | 69.7 (68.3, 71.1) | 98.8 |
| closed models only (Haiku, Luna) | 98.8 (99.1, 98.5) | 98.6 (99.0, 98.3) | 99.5 |

* **A few hundred texts close the gap.** 100 texts lift the closed models
  by ~20 points, 250 bring them within 2–4 points of RAID-level detection,
  and 2023 performance is unchanged (97.9 → 97.6).
* **It is the closed models' style, not my pipeline.** The open-model texts
  went through the same prompts, length matching and cleaning, yet training
  on them does nothing for Haiku or Luna. That is not a size effect: the
  open pool has 584 texts and 100 mixed texts already add ~20 points.
  Training on one closed model transfers to the other (96–98% when the tested
  model is held out, in both seeds). My hypothesis is that Anthropic's and
  OpenAI's 2026 models share a style that RAID's 2023 closed models, ChatGPT
  and GPT-4, did not have. With only two closed models, both sampled with API
  defaults and Haiku run through the Claude Code CLI, this is suggestive,
  not established.
* **Caveats.** Same prompts and domains as the test half (different titles);
  the closed models were the only ones sampled with API-default decoding
  (partly addressed above); a small threshold set (806 humans); and, most
  important, no 2025–26 human text. Thresholds are set on 2023-era human
  writing, so a detector tuned on 2026 assistant style could flag modern
  human writing that resembles it, and that false-positive rate is untested.
  I could not build a trustworthy set of recent human-only text.

### False alarms on human writing outside RAID

Testing the demo on a short note I wrote gave a score of 1.000, so I
measured false alarms directly ([`human_fpr.py`](src/raiddet/eval/human_fpr.py),
[`human_fpr.json`](results/final/human_fpr.json); full-precision model,
threshold set at 5% FPR on whole RAID-validation human texts, 300 texts per row;
as everywhere, "whole text" means the first 256 tokens the model reads).

**Length.** The first *N* words of held-out RAID texts:

| first words | 25 | 50 | 75 | 100 | 150 | whole text |
|---|---|---|---|---|---|---|
| human texts called AI | 91% | 80% | 60% | 37% | 12% | 4.7% |
| AI texts caught | 98% | 99% | 99% | 99% | 98% | 98% |

The AI texts are caught at every length, but human texts are not cleared
until about 150 words. The model has learned that a short text is AI-written:
RAID's human texts are whole documents, so it never saw a short human text in
training.

**Other human writing.** Public human-written corpora outside RAID, each text
scored whole:

| corpus | median words | called AI | at 100–200 words | at 200+ words |
|---|---|---|---|---|
| WritingPrompts stories (Reddit) | 507 | 21% | 19% | 21% |
| Yelp reviews | 107 | 45% | 13% | 30% |
| Reddit posts | 73 | 56% | 33% | 46% |
| Enron emails (AESLC) | 77 | 70% | 46% | 40% |
| tweets (TweetEval) | 21 | 89% | | |
| student essays (IvyPanda) | 678 | 99% | | 99% |

Even long texts are flagged 4–20 times more often than the 5% measured on
RAID. Reddit and reviews are RAID domains, but these texts come from other sources
(RAID's reviews are IMDb movie reviews, not Yelp), so a shift in source and
style alone is enough. The essay result is the most worrying, since essays are where
detectors are most used; the IvyPanda collection is a scrape of an essay
sample site whose authorship and dates I could not verify, so it may contain
edited or AI-assisted text, but 99% means the detector cannot be trusted on
formal essays. These corpora are older human writing; no large set of
verified human writing from 2025–26 exists, because authorship cannot be
checked after 2022.

What this means: the TPR numbers in this report are valid comparisons
*between detectors and generators* under one rule, but the absolute
false-positive rate is a property of the human data. A deployable detector
needs training data with human writing from every genre it will see, and
short excerpts of both classes. Both demos refuse texts under 100 words and
say that writing unlike RAID's domains is flagged more often.

### Training, tuning and ablations

![training curves](results/final/main_training_curves.png)

Final model: ModernBERT-base + LoRA r=16 (3.4M trainable of 153M parameters),
AdamW (lr 3e-4, weight decay 0.01), 6% warm-up then cosine decay, fp16 mixed
precision, gradient clipping at 1.0, dropout 0.1, and early stopping on
validation TPR. It was trained on 120,000 RAID texts (80/10/10 split by
source document, so no source article appears in two splits) for 2 epochs on
a Kaggle T4. The best checkpoint is at step 4,500 of 6,000.

The sweeps used a 20k-text subset for 1 epoch. They ran on raw text before
the shortcut was found, so they are used only to compare configurations with
each other ([`results/sweeps/`](results/sweeps/)):

| Experiment | Configuration → validation TPR@5%FPR |
|---|---|
| LR × LoRA rank | lr 1e-4: 85.1 · **3e-4: 91.2** · 1e-3: 90.4 (r16); rank 4: 88.2 · **16: 91.2** · 64: 91.7 (lr 3e-4) |
| Optimizer | **AdamW 89.4** · SGD + momentum 84.9 · Adam with L2 84.5 |
| What is trained | frozen encoder + head 67.7 (0.6M params) · **LoRA 89.9** (3.4M) · full fine-tune 92.0 (150M) |
| Attacked texts in training (equal size, 10k texts) | **with 86.8** · without 71.4 (attacked test 85.9 vs 69.8; clean test 96.4 vs 93.6); doubling to 20k with attacks adds 3.1 |
| Seed variance (3 seeds) | 89.9 ± 0.24 within one sweep; but the same configuration scored 89.4, 89.9 and 91.2 in three different sweeps (different machines and validation subsets), so differences under ~2 points are not meaningful |

**Design decision: LoRA r16, not full fine-tuning.** Full fine-tuning is about
2 points better on validation, but it means a 600 MB checkpoint, against a
13.6 MB adapter. It also makes a browser version harder. Rank 64 adds only 0.5
points (within noise) for 4× the parameters.

### Comparison with the RAID paper

Re-running the paper's detectors on raw text, as the paper did, reproduces
RoBERTa GPT-2: 58.0% against 59.1% reported in Table 15
([`paper_reproduction.csv`](results/final/paper_reproduction.csv)). RoBERTa
ChatGPT comes out about 12 points lower than reported, probably because the
paper thresholds on the full RAID test set and I use a sample of about 1.4k
human texts. On identical texts under an identical rule, my detector beats
both published detectors by 44–59 points on RAID and 60–62 points on RAID-2026.

**How much of that is the backbone?** The paper's detectors are RoBERTa models
trained on other data, so I also trained RoBERTa-base with exactly my recipe
(LoRA r16, same 120k normalized texts, two epochs, early stopping;
[`backbone_report.py`](src/raiddet/eval/backbone_report.py),
[`comparison.csv`](results/final/roberta/comparison.csv); one seed each, 95%
paired-bootstrap intervals for the difference):

| TPR @ 5% FPR | ModernBERT (mine) | RoBERTa, same recipe | difference |
|---|---|---|---|
| RAID clean | 97.9 | 96.8 | +1.1 [0.5, 1.6] |
| RAID attacked | 96.9 | 88.0 | +8.8 [8.2, 9.5] |
| RAID-2026 clean | 77.4 | 72.1 | +5.2 [4.0, 6.4] |
| RAID-2026 attacked | 78.7 | 62.9 | +15.8 [15.2, 16.3] |
| Claude Haiku 5.5 | 68.9 | 57.5 | +11.4 [9.0, 13.9] |
| GPT-6 Luna | 64.0 | 60.2 | +3.8 [1.2, 6.3] |
| attacked *human* texts flagged | 11.7 | 4.6 | +7.0 [6.1, 7.9] (worse) |

Most of the gain over the published detectors comes from the training data
and recipe: RoBERTa trained my way is within about a point of ModernBERT on
clean RAID text. ModernBERT adds about 5 points on clean 2026 text and is much
more robust to attacks, but without lookalike folding it flags more attacked
human texts (the homoglyph attack; folding brings this to 5.7%, see above).

### Ensemble, speed and deployment

* **Ensemble.** A logistic regression stacked on [mine, Binoculars,
  perplexity] is cross-fitted on two halves of RAID test. It gives the
  fine-tuned score the largest weight (about 5.0), Binoculars about 0.67 and
  perplexity −0.1 to −0.2 (two folds). It adds 0.3 points on RAID and 0.8 on 2026 clean, but
  loses 1.4 on attacked 2026 text. Mine and Binoculars fail on different texts
  (Spearman −0.04 on 2026 AI text), but Binoculars is too weak on 2026 text
  to help much. I keep the single model for the app.
* **Inference speed.** About 108 texts/s on a T4 (fp16, 256 tokens, batch 64).
  Scoring the 18.5k-text test split takes 169 s.
* **Browser model.** The demo runs an ONNX copy of the detector with 8-bit
  weights (280 MB instead of 599 MB). The first attempt, standard dynamic int8
  (weights *and* activations quantized), was not faithful: validation TPR
  fell from 94.1% to 82.2% and 2026 TPR from 72.7% to 55.3%
  (`results/final/web_model_check_attempt1_dynamic_int8.json`), because
  ModernBERT's GeGLU layers have large activation outliers. The export now
  builds three candidates and keeps the most faithful (`results/final/web_variants.json`):

  | candidate | size | val decision agreement | 2026 TPR (PyTorch 73.0%) |
  |---|---|---|---|
  | weight-only 8-bit (chosen) | 280 MB | 99.8% | 72.5% |
  | weight-only 4-bit | 225 MB | 98.0% | 68.5% |
  | dynamic int8, per-channel | 151 MB | 65.4% | 5.3% |

  Full check of the chosen model (`results/final/web_model_check.json`): it
  makes the same AI/human decision as the PyTorch model on 99.9% of
  validation, 99.8% of RAID-test and 99.5% of 2026 texts; TPR 93.9% vs
  93.8% (val) and 72.4% vs 72.7% (2026), each at its own 5%-FPR threshold.
  (These thresholds come from validation human texts, as the demos use, so
  the 2026 TPR here, ~73%, is below the headline's 77.4%, whose threshold is
  set on RAID-test human texts.)
  The weight-only 8-bit operator does not load in the ONNX Runtime Web build
  that transformers.js 3.8.1 bundles, so the page runs the model on ONNX
  Runtime Web 1.31 directly and uses transformers.js only to tokenize. Running
  the page's own script under Node on 40 test texts also caught a tokenizer
  difference: transformers.js drops the closing `[SEP]` when it truncates at
  256 tokens, which changed the verdict on 8 of the 40 texts. After the fix the
  page matches Python to within 3e-6 in probability, with the same decision on
  all 40 (`src/app/web_runtime_check.py`, `results/final/web_runtime_check.json`).
* **Short texts, and the sentence view.** Testing the demo with a 65-word note
  I wrote gave a score of 1.000, and the first sentence view
  (each sentence scored with one neighbour on each side) marked most sentences
  of human texts as AI. The model was trained on whole documents of a few
  hundred words, so short passages are out of distribution. I measured this on
  passages cut from 200 RAID-validation human and 400 AI texts
  (`src/app/window_calibration.py`, `results/final/window_calibration.json`;
  full-precision model, 3 passages per text):

  | passage | median words | AUROC | human passages called AI at the whole-text threshold | TPR at a 5%-FPR passage threshold (val / 2026) |
  |---|---|---|---|---|
  | sentence ±1 | 45 | 0.83 | 81% | 59% / 44% |
  | sentence ±2 | 71 | 0.88 | 64% | 75% / 49% |
  | ≥60 words | 71 | 0.92 | 58% | 82% / 62% |
  | ≥100 words | 110 | 0.95 | 23% | 91% / 70% |
  | whole text | | 0.97 | 5% (by construction) | 96% / 76% |

  Both demos now give no verdict under 100 words (cutting whole human texts
  to their first 100 words gets 37% of them called AI, see *False alarms on
  human writing outside RAID*), warn when a text of 100–200 words is called AI, and show the sentence view only for texts of 200+ words,
  scoring each sentence inside a passage of at least 100 words against its own
  threshold (0.93, 5% of human passages). This is a real limitation of the
  detector, not only of the demo: its 5% false-positive rate holds for
  document-length text in RAID's domains, and short or personal writing (notes,
  messages) is flagged far more often. Training on random short excerpts of
  both classes is the obvious fix and is left for future work.

## Individual Contributions

Solo project (GitHub: Naimy441). AI development tools were used as
described in [ATTRIBUTION.md](ATTRIBUTION.md).
