# Attribution

## Datasets

| Resource | Use | Licence |
|---|---|---|
| [RAID](https://github.com/liamdugan/raid) — Dugan et al., *RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors*, ACL 2024 ([paper](https://arxiv.org/abs/2405.07940), [HF dataset](https://huggingface.co/datasets/liamdugan/raid)) | Training, validation and test data; titles and prompts for my 2026 set | MIT |
| American→British spelling list from [hyperreality/American-British-English-Translator](https://github.com/hyperreality/American-British-English-Translator) | Used by RAID's `alternative_spelling` attack (vendored copy) | see that repository |
| RAID-2026 (this project) | My new test set, generated with the models below | released with this repo |
| Human-written text outside RAID, streamed from the Hugging Face Hub (300 texts each; nothing redistributed): [AESLC](https://huggingface.co/datasets/Yale-LILY/aeslc) (Enron emails, Zhang & Tetreault 2019), [Yelp Review Full](https://huggingface.co/datasets/Yelp/yelp_review_full) (Zhang et al. 2015), [WritingPrompts](https://huggingface.co/datasets/euclaise/writingprompts) (Fan et al. 2018), [IvyPanda essays](https://huggingface.co/datasets/qwedsacf/ivypanda-essays), [TweetEval sentiment](https://huggingface.co/datasets/cardiffnlp/tweet_eval) (Barbieri et al. 2020), [Reddit title-body](https://huggingface.co/datasets/sentence-transformers/reddit-title-body) | False-alarm measurement (`src/raiddet/eval/human_fpr.py`) | each dataset's own licence/terms |

## Code I did not write

| Code | Where | Licence |
|---|---|---|
| RAID adversarial attacks (`generation/adversarial`) | `third_party/raid_attacks/` — unmodified except `alternative_spelling.py`, changed to read the spelling list from a local file instead of downloading it at runtime | MIT (`third_party/raid_attacks/LICENSE`) |

## Models

| Model | Role | Access |
|---|---|---|
| Claude Haiku 5.5 (Anthropic) | 2026 text generator for data | Claude Code CLI |
| GPT-6 Luna (OpenAI) | 2026 text generator for data | OpenAI API |
| Qwen3.5-4B (Alibaba, Apache-2.0) | 2026 text generator for data | Hugging Face |
| Phi-4-mini-instruct (Microsoft, MIT) | 2026 text generator for data | Hugging Face |
| SmolLM3-3B (Hugging Face, Apache-2.0) | 2026 text generator for data | Hugging Face |
| Qwen2.5-1.5B and Qwen2.5-1.5B-Instruct (Apache-2.0) | observer / performer for the Binoculars zero-shot baseline | Hugging Face |
| ModernBERT-base (Answer.AI, Apache-2.0) | encoder fine-tuned as my detector | Hugging Face |
| RoBERTa-base (Meta AI, MIT) | backbone control, fine-tuned with my recipe | Hugging Face |
| RAID's published RoBERTa detectors: `openai-community/roberta-base-openai-detector` (GPT-2) and `Hello-SimpleAI/chatgpt-detector-roberta` (ChatGPT) | published baselines | Hugging Face |
| Claude Opus 5.5 (Anthropic) | wrote two demo texts (team email, short essay), labelled as such in the demo | Claude Code |

Method reference: Binoculars — Hans et al., *Spotting LLMs With Binoculars:
Zero-Shot Detection of Machine-Generated Text*, ICML 2024. I implemented the
score myself (`src/raiddet/detect/zeroshot.py`) from the paper's formula.

## Libraries

PyTorch, Hugging Face `transformers`, `peft`, `accelerate`, `pandas`,
`pyarrow`, `scikit-learn`, `matplotlib`, `nltk`, `regex`, `openai`,
`python-dotenv`, `requests`, `gradio`, `huggingface_hub`, `onnx`, `onnxscript` and
`onnxruntime` (ONNX export and 8-bit quantization), ONNX Runtime Web and transformers.js
(in-browser inference and tokenization), the `kaggle` CLI, and Google's `google-colab-cli` for running jobs
on Colab GPUs. The video slides are built with Marp (`@marp-team/marp-cli`, MIT) and python-docx.

## Use of AI development tools

This project was built using Claude Code as a pair
programmer, which the course allows for the final project. Every source file
that was made with AI says so in its module docstring.

**What AI generated.** First drafts of essentially all code in `src/`:
the RAID streaming sampler, split logic, generation job builder, provider
wrappers, resumable parallel runner, cleaning rules, the Colab orchestration
shell scripts, the Binoculars / perplexity scorer, the fine-tuning script and
the metrics module, plus first drafts of the documentation.

**What I did.** I designed and led the project: I chose the research
question and the dataset, designed the experiments and the new 2026 test set,
chose the models, compute and deployment, and decided what to report. I
reviewed the results throughout, tested the detector and the demo myself,
and pushed back when something looked wrong. Several of the project's main
findings, including the formatting shortcut and the false alarms on human
writing, came out of that checking. I used Claude Code as a pair programmer
to implement and debug those decisions.

**What had to be debugged or reworked** (includes problems I had to work through as the project went on):

1. *Disk space.* The plan to download RAID failed: the train file is 11.8 GB
   and the laptop had 9.9 GB free, and Hugging Face's Parquet copy turned out
   to be only a partial conversion. Reworked into a streaming sampler that
   never stores the full file.
2. *pandas 3 change.* `groupby(...).apply` no longer passes the grouping
   column to the function, which broke the job builder (`KeyError: 'domain'`);
   rewritten with an explicit loop.
3. *Length mismatch.* A pilot showed GPT-6 Luna wrote 109 words where Haiku
   wrote 290 for the same prompt — a free shortcut for any detector. Added a
   target length from the paired human text, then capped it at 600 words after
   seeing 2,800-word targets.
4. *Markdown leakage.* Closed models format recipes with `##` headings and
   bold, which RAID's plain-text human data never has. The first cleaner only
   removed a leading heading and also deleted a legitimate bold line
   ("Serves 6"); rewritten to strip all heading marks and bold everywhere and
   to drop a bold first line only when it matches the title.
5. *Colab reliability.* Long `colab exec` calls dropped their websocket mid-run
   ("Connection was lost"), and the exit trap failed to stop the VM, leaving it
   running; two copies of the script then ran against one session. Redesigned
   so jobs run with `nohup` on the VM and the laptop only uploads, polls and
   downloads.
6. *Throughput.* The first open-model pilot looked 4x too slow because batches
   were partly empty; after measuring full batches I cut the open-model share
   to 400 texts per model so detector training wasn't blocked for hours.
7. *RAID's attack code* fetched a word list from GitHub at import time and
   needed `nltk`; vendored the list and patched one line.
8. *Refusals the filter missed.* Haiku 5.5 refused 9 "BBC news" prompts about
   real people, and GPT-6 Luna answered 25 with clarifying questions ("Which
   specific BBC article do you mean?"). The first refusal regex only matched
   straight apostrophes (`can't`), not Luna's curly ones (`can’t`); widened it
   after reading the dropped texts.
9. *Binoculars out of GPU memory.* The first zero-shot run crashed with CUDA OOM:
   with Qwen's 152k-token vocabulary, fp32 logits for a batch of 16 × 512
   tokens are ~5 GB per model. Rewrote the scorer to keep fp16 outputs, upcast
   one tensor at a time, free intermediates, and use batch 4.
10. *A hung status poll.* The local script never noticed that crash because
    one `colab exec` poll call hung for 10+ minutes (the CLI's own timeout
    only counts silence after output starts). Added a hard wall-clock limit
    around every poll.
11. *Upload size limit.* The first sweep ran with no training data: Colab's
    upload endpoint returned HTTP 400/500 for the 142 MB training file, and the
    runner carried on regardless, so every run crashed after 6 s. Added
    compact upload copies (only used columns, zstd, training set in two 38 MB
    parts) and made the runner stop on any failed upload.
12. *Colab's daily GPU limit.* After ~6 GPU-hours in one day, every new Colab
    GPU request failed with "Service Unavailable", so the optimizer and
    ablation sweeps could not start. Measured the laptop (8 GB M3) as a
    fallback: it ran out of memory at batch 32 and trained ~4x slower than a
    T4 at batch 8. Moved the remaining GPU work to Kaggle with a small job
    runner (`src/kaggle/kjob.py`) that embeds the scripts in the job and uses
    both of Kaggle's T4s in parallel. Kaggle allows two GPU jobs at once, so
    jobs are queued.
13. *Too few human texts behind the threshold.* The capped RAID test file had
    only ~540 clean human texts, so a 5% FPR threshold rested on ~27 texts.
    Rebuilt the evaluation file from the whole test split (1,369 clean human
    texts) with a fixed sample per attack.
14. *An interrupted sweep.* Stopping background tasks in the editor also
    killed the local orchestration script, whose exit trap then stopped the
    Colab VM with half a sweep on it. Since then long-running local scripts
    are started detached (`nohup ... & disown`).

15. *Markdown italics.* A re-check of cleaned texts found `*word*` and
    `_word_` emphasis surviving in some open-model outputs, a formatting cue
    no human RAID text has. Added an italics rule to the cleaner; 773 texts
    changed, none dropped (`src/raiddet/gen/clean.py`).
16. *A formatting shortcut in the benchmark.* My first fine-tuned detector
    scored suspiciously high, so I trained a logistic regression on 14
    surface features only (line breaks, spacing, quote characters, ...). It
    caught 77% of RAID AI texts and 66% of 2026 texts at 5% FPR without
    reading a single word: scraped human text keeps its line wraps, AI text
    does not. I added text normalization (`src/raiddet/detect/textnorm.py`)
    to every detector, the app and the browser demo, which drops the
    shortcut to 20% / 9% (chance is 5%), and retrained the final model on
    normalized text (`src/raiddet/eval/shortcut_check.py`).
17. *A confounded ablation.* The "no attacked training data" run also had 10x
    less training text, so its drop could not be blamed on the attacks. Added
    a control run with the same 10k texts including attacks (`ablate_ctrl`).
18. *Kaggle limits.* Kaggle allows two GPU sessions at once and its CLI can
    neither show logs nor cancel a running job, so jobs are queued by small
    wait-then-push scripts, and each job writes its own status file.
19. *No free GPU hosting for the demo.* Hugging Face now charges for Gradio
    Spaces, so the public demo runs the model in the visitor's browser
    instead: the LoRA adapter is merged, exported to ONNX and quantized to
    8-bit (`src/app/export_onnx.py`), and its agreement with the
    full-precision model is measured before use. The export took five
    attempts (optimum/diffusers clash, missing onnxscript, a tokenizer saved
    by transformers 5, then a first int8 model that lost 12 points of TPR);
    the fix was weight-only 8-bit quantization, chosen by measurement.
20. *The browser page disagreed with Python.* Running the page's own script
    under Node showed different verdicts on 8 of 40 texts: transformers.js
    drops the closing `[SEP]` token when it truncates, and the 8-bit operator
    does not load in the ONNX Runtime Web build that transformers.js bundles.
    Fixed by restoring `[SEP]` and running ONNX Runtime Web 1.31 directly
    (`src/web/worker.js`, `src/app/web_runtime_check.py`).
21. *The detector calls short and unfamiliar human text AI.* I tested the demo
    on a note I wrote and got 1.000; the first sentence view also marked most
    of my own essay as AI. Measured it (`window_calibration.py`,
    `human_fpr.py`): human texts cut to 50 words are flagged 80% of the time,
    emails 70%, essays 99%. The demos now refuse texts under 100 words and
    score the sentence view on calibrated 100-word passages, and the README
    reports this as the detector's main limitation.
22. *Template texts missed by cleaning.* 62 RAID-2026 texts are fill-in
    templates ("born on [insert date]"); found while choosing demo examples,
    disclosed with their effect on the results (`docs/gen2026_dataset.md`).
23. *Lookalike letters.* The homoglyph attack made the detector flag 70% of
    attacked human texts; added confusable-letter folding to normalization
    (4.8%).

