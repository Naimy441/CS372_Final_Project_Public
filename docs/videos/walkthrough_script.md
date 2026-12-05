# Technical walkthrough script (target 8–9 min)

Audience: an ML engineer / grader. Goal: show how the pieces fit, where each
ML technique lives in the code, and what was hard. Screen = editor + slides.
Numbers are from `results/final/`. Slides: `slides/walkthrough.pdf`;
the per-slide spoken text is in `video_scripts.docx`.

---

## 1. Question and pipeline (0:00–0:50)

**Slide:** pipeline diagram

```
RAID (2023, 11 generators) ──► splits by source ──► normalize ──► ModernBERT+LoRA ─┐
RAID-2026 (5 new generators) ─► clean ─► RAID attacks ─────────────────────────────┼─► same threshold rule ─► TPR@5%FPR
published RoBERTa detectors, Binoculars, perplexity ───────────────────────────────┘        └─► ensemble, app, browser demo
```

> The question: do detectors trained on RAID (Dugan et al., ACL 2024) transfer
> to 2026 models? Everything is scored with RAID's own metric: true-positive
> rate at the threshold that gives 5% false positives on human text. Every
> component feeds that one comparison.

## 2. Code map (0:50–1:30)

**Screen:** `src/` tree.

- `raiddet/data/`: streaming RAID sampler, splits by `source_id` hash (80/10/10,
  so one source article never sits in two splits), upload files.
- `raiddet/gen/`: RAID-2026 generation: prompt builder, provider wrappers
  (OpenAI API, Claude Code CLI; open models with batched `generate()` on a
  Colab GPU, using RAID's four decoding settings), resumable parallel runner,
  cleaning; `raiddet/attacks/` applies RAID's own attack code (`third_party/`).
- `raiddet/detect/`: `finetune.py` (my detector), `sweep.py`,
  `zeroshot.py` (Binoculars/perplexity), `published_detectors.py`,
  `textnorm.py`.
- `raiddet/eval/`: metrics, `final_eval.py`, `shortcut_check.py`, sweep
  reports.
- `app/`: Gradio app, model packaging, ONNX export, Space deploy; `web/`:
  the in-browser page; `kaggle/kjob.py`: GPU job runner.

## 3. RAID-2026 dataset (1:30–2:30)

**Screen:** `docs/gen2026_dataset.md` cleaning table, one raw vs cleaned example.

> Same RAID titles and prompt templates, five 2026 generators. The
> engineering was in making generations comparable: length matching, removing
> chat wrappers ("Sure! Here's..."), Markdown headings and italics,
> refusal filtering, a 40-word minimum, deduplication, then RAID's attacks
> (8 of 11; paraphrase, synonym and misspelling need models or resources
> I did not reproduce). 3,466 clean texts, 27,728 attacked.

## 4. ModernBERT and LoRA (2:30–4:00)  *(Demonstrating Understanding)*

**Slide:** encoder block diagram.

> ModernBERT-base is a 22-layer encoder (149M parameters). Each layer is
> self-attention plus a gated (GeGLU) feed-forward block, with pre-layer-norm.
> Attention: every token makes a query, key and value; the weight on token j
> for token i is softmax(q_i·k_j/√d), so each token's new representation is a
> weighted average of the others' values. ModernBERT alternates global
> attention (every 3rd layer) with local 128-token sliding windows, and encodes
> position with rotary embeddings, which rotate q and k by an angle that
> depends on position so their dot product depends only on relative distance.
> For classification, the final hidden states are mean-pooled over tokens,
> passed through a small head (dense + GELU + layer norm) and a linear layer to two logits: human vs AI.
>
> **Slide:** LoRA: W x + (α/r)·B A x.
>
> Fine-tuning all 149M weights works (92.0% val TPR) but produces a
> 600 MB checkpoint. LoRA freezes W and learns a low-rank update BA, rank 16,
> on every linear layer; B starts at zero so training starts from the
> pretrained model. That's 3.4M trainable parameters (2.3%) and a 13 MB adapter,
> at a cost of about 2 points (89.9 vs 92.0). That trade-off is
> the documented design decision: deployability over 2 points.
>
> **Screen:** `finetune.py`: AdamW with weight decay, warmup + cosine LR,
> fp16 autocast with a GradScaler, gradient clipping at 1.0, classifier dropout,
> early stopping on validation TPR@5%FPR (not loss, because the metric is
> threshold-based).

## 5. Baselines (4:00–4:50)

> Two published detectors from the RAID paper's tables, run on my split
> with my threshold: RoBERTa-base trained on GPT-2 output, and RoBERTa trained
> on ChatGPT answers (HC3). My pilot reproduced the paper's RoBERTa-GPT2
> number: 58.0% vs 59.1%.
>
> Zero-shot: Binoculars (Hans et al., 2024) divides the observer model's
> log-perplexity on the text by the cross-perplexity between the observer and a
> performer model, a measure of how surprising the text is *relative to how
> surprising an LLM would find it*. I implemented it with the
> Qwen2.5-1.5B base/instruct pair; plain perplexity is the second baseline.

## 6. The formatting shortcut (4:50–5:50)  *(the key finding)*

**Screen:** `results/final/shortcut_check.csv`.

> Early results looked too good. `shortcut_check.py` trains a logistic
> regression on 14 surface features (newlines per word, single-newline wraps,
> curly quotes, double spaces, ...) with no access to the words. Raw text:
> 77% TPR on RAID, 66% on 2026. The biggest weights were on newlines and
> single-newline wraps, because scraped human text keeps its layout. After
> `textnorm.normalize` (collapse whitespace, ASCII quotes and dashes, strip
> zero-width characters): 20% and 9%, near the 5% chance level. So every
> detector, the app and the browser demo see normalized text, and the final
> model was retrained on it. The 2x2 table (`raw_vs_norm.csv`) shows how much of the original model's
> score depended on layout: trained on raw text it gets 94.9% on raw 2026 text
> but 41.0% once the layout is removed; trained on normalized text, 57.0%. Side effect: normalization undoes three of RAID's attacks
> (whitespace, paragraph insertion, zero-width spaces), which I report
> separately rather than count as robustness.

## 7. Experiments (5:50–7:00)

**Screen:** `results/sweeps/*/curves.png`, ablation table.

> - LR × rank sweep: lr 3e-4 best; r16 within 0.5 points of r64 at a quarter
>   of the parameters.
> - Optimizers: AdamW 89.4 val, SGD+momentum 84.9, Adam with L2 84.5:
>   decoupled weight decay matters.
> - Seeds: 89.9 ± 0.24, so differences above ~0.5 points are real.
> - Ablations: frozen backbone 67.7 → LoRA 89.9 → full 92.0; removing attacked
>   training texts at the same 10k size drops val TPR from 86.8 to 71.4
>   and attacked-test TPR from 85.9 to 69.8.
> - Training curves for the final model: best checkpoint at step 4,500 of 6,000 (val TPR 94.2%)
>   (`main_training_curves.png`).

## 8. Results (7:00–8:00)

**Screen:** `results/final/headline.png`, per-generator and per-attack tables.

> Mine: 97.9% on RAID [97.4–98.4] → 77.4% on 2026 [75.8–78.8]. Best baseline,
> Binoculars: 62.0% → 27.9%; the published RoBERTa detectors 54.1% / 39.0% → 15–17%.
> Open 2026 models are caught 95–99%; Haiku 5.5 69% and GPT-6 Luna 64% cause 97% of
> misses. Poetry is the hardest domain (46%), default decoding the hardest setting.
> Homoglyphs make the model flag 70% of attacked *human* texts (rare tokens push
> scores up); spelling and deletion attacks cost 2–3 points. Ensemble weight is
> mostly on my logit (≈5.0 vs 0.67 Binoculars): +0.3 on RAID, +0.8 on 2026.
> About 108 texts/s on a T4. Biggest weakness: false alarms outside RAID. Human
> texts cut to 50 words are called AI 80% of the time; Enron emails 70%, Yelp
> reviews 45%, long stories 21%, student essays 99%. The 5% FPR is a property
> of RAID's human data, not of the detector.

## 9. Deployment (8:00–8:40)

> Two demos. The Gradio app is the full-precision reference, with a request
> queue (rate limit), a cache, error handling and request logging that stores
> hashes, not text. The public demo is a free static Hugging Face Space: the
> adapter is merged, exported to ONNX with weight-only 8-bit weights, and runs in the
> browser with ONNX Runtime Web. `export_onnx.py` measures the cost:
> the first try, standard dynamic int8, dropped 2026 TPR from 73% to 55%;
> weight-only 8-bit agrees with the full model on 99.5–99.9% of decisions.
> Lesson: measure the compressed model, don't assume it.

## 10. Challenges and what's next (8:40–9:10)

> Hardest parts: the shortcut, free-GPU logistics (Colab's daily cap, then
> Kaggle's two-session limit), and making 2026 generations comparable to
> 2023 ones. Adding 2026 text is already measured (250 texts bring the 2026
> test half to ~97%; see README). Next: train on short and informal human
> writing to cut false alarms, and refresh with each new model release.
