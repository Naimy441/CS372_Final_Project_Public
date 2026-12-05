---
marp: true
theme: editorial
paginate: true
footer: "RAID-2026 - technical walkthrough - Abdullah Naim"
---

<!-- _class: title -->
<!-- _paginate: false -->
<!-- _footer: "" -->

### COMPSCI 372 final project - technical walkthrough
# Do RAID-trained detectors transfer to 2026 models?

Abdullah Naim

---

## Question and pipeline

![w:1130](img/pipeline.png)

<p class="note">Metric: RAID's own, the share of AI texts caught (TPR) at the threshold that flags 5% of human texts.</p>

---

## Code map

<div class="cols">
<div>

- `raiddet/data/`: streaming RAID sampler, 80/10/10 split by `source_id` hash
- `raiddet/gen/`: RAID-2026 prompts, provider wrappers, resumable runner, cleaning
- `raiddet/attacks/`: RAID's own attack code (`third_party/`)

</div>
<div>

- `raiddet/detect/`: `finetune.py`, `sweep.py`, `zeroshot.py`, `published_detectors.py`, `textnorm.py`
- `raiddet/eval/`: metrics, `final_eval.py`, `shortcut_check.py`, reports
- `app/` Gradio app - `web/` browser demo - `kaggle/kjob.py` GPU jobs

</div>
</div>

---

## RAID-2026: making new generations comparable

<div class="cols">
<div>

- Same RAID titles and prompt templates
- 5 generators: Claude Haiku 5.5, GPT-6 Luna, Qwen3.5-4B, Phi-4-mini, SmolLM3-3B
- RAID's 4 decoding settings for open models
- Cleaning: length matching, strip chat wrappers and Markdown, drop refusals, 40-word minimum, dedupe

</div>
<div>
<div class="cols3" style="grid-template-columns:1fr;gap:18px;margin:0">
<div><p class="k">3,466</p><p>clean AI texts</p></div>
<div><p class="k">27,728</p><p>attacked copies (8 of RAID's 11 attacks)</p></div>
</div>
</div>
</div>

---

## ModernBERT-base encoder

![w:1100](img/encoder.png)

<p class="note">22 layers, 149M parameters. Attention: each token's new vector is a weighted average of the others' values, weights softmax(q<sub>i</sub>·k<sub>j</sub>/√d).</p>

---

## LoRA: train a small update, freeze the rest

![w:1080](img/lora.png)

<p class="note">Full fine-tuning: 92.0% val TPR, 600 MB. LoRA r16: 89.9%, 13 MB. I chose deployability over 2 points.</p>

---

## Training loop (`finetune.py`)

- AdamW with decoupled weight decay
- Linear warmup, then cosine learning-rate decay
- fp16 autocast with a GradScaler; gradient clipping at 1.0
- Classifier dropout
- Early stopping on **validation TPR@5%FPR**, not loss, because the metric depends on a threshold
- Final model: 120k normalized RAID texts, 2 epochs, lr 3e-4, first 256 tokens

---

## Baselines, all on my split with my threshold

<div class="cols">
<div>
<h3>Published detectors</h3>

- RoBERTa-base trained on GPT-2 output
- RoBERTa trained on ChatGPT answers (HC3)
- Reproduced the paper's GPT-2 detector: **58.0% vs 59.1%**

</div>
<div>
<h3>Zero-shot</h3>

- **Binoculars**: observer log-perplexity ÷ observer–performer cross-perplexity
- Qwen2.5-1.5B base/instruct pair (paper: Falcon-7B)
- Plain perplexity

</div>
</div>

---

<!-- _class: split -->

## The formatting shortcut

<div>

- `shortcut_check.py`: logistic regression on 14 layout features, no words
- Biggest weights: newlines and single-newline wraps
- `textnorm.normalize`: collapse whitespace, ASCII quotes and dashes, strip zero-width characters
- Raw-trained model: 94.9% on raw 2026 text, **41.0%** once layout is removed

</div>

![w:560](img/shortcut.png)

---

## Experiments

| Experiment | Result (validation TPR@5%FPR) |
|---|---|
| LR × rank sweep | lr 3e-4 best; r16 within 0.5 pt of r64 at ¼ the parameters |
| Optimizers | AdamW 89.4 - SGD+momentum 84.9 - Adam+L2 84.5 |
| Seeds | 89.9 ± 0.24, so gaps above ~0.5 pt are real |
| Fine-tuning depth | frozen 67.7 → LoRA 89.9 → full 92.0 |
| No attacked training texts | val 86.8 → 71.4, attacked test 85.9 → 69.8 |

---

## Training curves of the final model

![h:470](../../../results/final/main_training_curves.png)

---

## Results

![h:455](img/headline.png)

---

## Where it fails

<div class="wide">
<div>

![w:700](img/per_model.png)

</div>
<div>

- Haiku 5.5 and GPT-6 Luna: **97% of misses**
- Poetry hardest (46%), default decoding hardest
- Homoglyphs: 70% of attacked **human** texts flagged
- Ensemble with Binoculars: +0.3 RAID, +0.8 2026
- ~108 texts/s on a T4

</div>
</div>

---

## Closing the gap with 2026 data

<div class="wide">
<div>

![w:700](img/amount.png)

</div>
<div>

- 250 texts → 97% on the 2026 test half
- Leave one model out: Haiku 96.8, Luna 97.3
- Train on open models only: Haiku 69.4, Luna 69.7
- Train on closed only: 98.8 / 98.6
- RAID accuracy unchanged

</div>
</div>

---

## Is it the backbone? RoBERTa, same recipe

![h:400](img/roberta.png)

<p class="note">ModernBERT wins on 2026 text (+5.2 pts, CI 4.0–6.4) and on attacks, but flags more attacked human text (11.7% vs 4.6%).</p>

---

## Biggest weakness: false alarms on short text

![h:440](img/false_length.png)

<p class="note">Demos refuse under 100 words and warn under 200.</p>

---

## …and on human writing unlike RAID's

![h:420](img/false_corpora.png)

<p class="note">The 5% FPR is a property of RAID's human data, not of the detector.</p>

---

## Deployment

<div class="cols">
<div>
<h3>Gradio app (reference)</h3>

- Full precision
- Request queue, cache, error handling
- Logs hashes, never text

</div>
<div>
<h3>Static Hugging Face Space</h3>

- Merge adapter → ONNX → weight-only 8-bit
- Runs in the browser (ONNX Runtime Web)
- Dynamic int8: 2026 TPR 73% → **55%**
- Weight-only 8-bit: 99.5–99.9% agreement

</div>
</div>

<p class="note">Lesson: measure the compressed model, don't assume it.</p>

---

## Challenges and what's next

<div class="cols">
<div>
<h3>Hardest parts</h3>

- Finding the layout shortcut
- Free-GPU logistics (Colab cap, Kaggle limits)
- Making 2026 generations comparable

</div>
<div>
<h3>Next</h3>

- Train on short and informal human text to cut false alarms
- Refresh with each new model release
- Keep the homoglyph mapping in the pipeline

</div>
</div>
