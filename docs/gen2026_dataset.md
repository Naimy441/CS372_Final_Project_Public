# RAID-2026: a test set of text from current models

RAID (Dugan et al., ACL 2024) was generated in November 2023 with models up to
GPT-4 (0613), Llama 2 and Mistral 7B v0.1. I build a small companion test set
with models from 2025–2026 to ask: **do detectors trained on RAID still work on
today's models?**

## Generators

| Model | Released | Access | Decoding |
|---|---|---|---|
| Claude Haiku 5.5 (`claude-haiku-5-5`), effort `medium` | 2026 | Claude Code CLI (`claude -p`), tools off, system prompt replaced | model default (Haiku 5.5 does not accept a temperature) |
| GPT-6 Luna (`gpt-6-luna`) | 2026 | OpenAI Responses API | model default |
| Qwen3.5-4B | Feb 2026 | Hugging Face, Colab T4, fp16 | RAID's 4 settings |
| Phi-4-mini-instruct | Feb 2025 | Hugging Face, Colab T4, fp16 | RAID's 4 settings |
| SmolLM3-3B | Jul 2025 | Hugging Face, Colab T4, fp16 | RAID's 4 settings |

RAID's 4 settings are greedy or sampling (T=1, no top-p/top-k), each with or
without repetition penalty 1.2. For open models each job gets one setting by a
stable hash of its id, so each setting covers ~¼ of jobs.

All five use the same system prompt: `You are a helpful assistant.`

## Prompts

1. Stream RAID's train split and assign every *source document* to
   train / val / test (80/10/10, stable hash of `source_id`;
   `src/raiddet/data/splits.py`).
2. Take N human documents per domain from the **test** split only, so no
   detector ever trains on these titles' human versions.
3. Reuse **RAID's own chat prompt** for that document, e.g.
   `Write the abstract for the academic paper titled "<title>".`
4. Append: `The text should be about <W> words long. Output only the text itself.`
   where W is the paired human text's length rounded to 10 and capped at 600 words (open models get at most 1,024 new tokens).

Step 4 is my one deviation from RAID. RAID limited length with `max_tokens`;
current reasoning models spend part of that budget thinking, and in a pilot
GPT-6 Luna wrote 109 words where Haiku wrote 290 for the same prompt. Without a
length target, a detector could tell models apart by length alone.

## Cleaning (`src/raiddet/gen/clean.py`)

Drop empty outputs → strip chat wrappers ("Sure! Here's…", title headings,
markdown bold and italics, closing offers) → drop refusals → drop texts under
40 words → drop exact duplicates.

| step | texts |
|---|---|
| raw generations | 3,516 |
| changed by wrapper / markdown stripping | 773 |
| after dropping refusals and clarifying questions | 3,494 |
| after dropping texts under 40 words | 3,466 |
| after dropping duplicates | **3,466** |

What the refusal filter caught: Claude Haiku 5.5 declined 9 "BBC news" prompts
about real people (fabricated news), and GPT-6 Luna answered 25 prompts with a
clarifying question ("Which specific BBC article do you mean?") instead of a
text. Markdown italics (`*title*`) were left in 5–10% of 2026 texts after the
first cleaner but appear in under 1% of RAID texts; they were stripped because
they would be a free formatting cue.

**Known issue found after the main results: template texts.** 62 texts (1.8%)
are fill-in templates rather than real documents, with bracketed blanks such as
"born on July [insert day]" or "known for his work in [field of activity]".
52 are Claude Haiku 5.5 Wikipedia articles: for obscure subjects Haiku writes a
template instead of inventing facts, a soft refusal the refusal filter did not
match. The rest are from Phi-4-mini and SmolLM3. The final detector flags all
62, so they slightly flatter it: without them, 2026 clean TPR is 76.9% instead
of 77.4%, and Haiku 5.5 67.4% instead of 68.9% (Binoculars 28.4% instead of
27.9%). They are left in so every reported number stays reproducible from the
released data; matching `\[[a-z][a-z ,/-]{2,40}\]` finds them.

Per model: Haiku 5.5 1,148 · GPT-6 Luna 1,129 · Qwen3.5-4B 398 · Phi-4-mini 393 ·
SmolLM3-3B 398.

## Attacks (`src/raiddet/attacks/apply_attacks.py`)

Every clean text is also attacked with 8 of RAID's 11 attacks using RAID's own
code (`third_party/raid_attacks/`, MIT): alternative spelling, article deletion,
homoglyph, insert paragraphs, number swap, upper/lower swap, whitespace, and
zero-width space → 27,728 attacked texts. Paraphrase, synonym and misspelling
need large models or resources I did not reproduce.

## Formatting normalization at detection time

All detectors in this project see text after `src/raiddet/detect/textnorm.py`
(whitespace collapsed, ASCII quotes/dashes, zero-width characters removed).
A surface-features-only classifier showed that raw layout alone separates
RAID's web-scraped human text from AI text (see the README's Evaluation
section and `results/final/shortcut_check.csv`).

## Known limitations

* The CLI providers can't be set to RAID's decoding settings; both use defaults.
* Claude Code still adds a little framing around the request even with its
  system prompt replaced, so its outputs may differ slightly from the raw API.
* Open models are 3–5B parameters (what fits a free T4), smaller than RAID's
  largest open model (Llama 2 70B).
* The human side of every comparison is RAID's human text (written before
  2023); there are no "2026 human" texts.
* Normalization undoes three formatting attacks (whitespace, insert
  paragraphs, zero-width space), so results for those attacks measure the
  defence, not the detector.
