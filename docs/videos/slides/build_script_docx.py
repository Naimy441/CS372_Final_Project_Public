"""Build docs/videos/video_scripts.docx: what to say on each slide, both videos.

    pip install python-docx
    python docs/videos/slides/build_script_docx.py

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_BREAK
from docx.shared import Pt, RGBColor

OUT = Path(__file__).resolve().parents[1] / "video_scripts.docx"
SPACE = "https://huggingface.co/spaces/AbdullahNaim/raid-2026-detector"

DEMO = [
    ("Title", "0:00", [
        "Hi, I'm Abdullah Naim. This is my COMPSCI 372 final project: do AI detectors trained on 2023 chatbots catch 2026 ones?"]),
    ("AI detectors decide real things", "0:10", [
        "Schools and websites now use AI detectors to decide whether writing came from a person or a chatbot, "
        "and a student can be accused of cheating over one.",
        "But detectors learn from examples, and the best public benchmark, RAID, was built from chatbots of 2023. "
        "People use 2026 models now.",
        "So my question was simple: do detectors trained on 2023 AI writing still catch 2026 AI writing?"]),
    ("What I built", "0:40", [
        "First, I built a new test set, RAID-2026. I gave five current models, including Claude Haiku 5.5 and GPT-6 Luna, "
        "the same writing tasks the 2023 benchmark used, from news articles to recipes and poems. That gave about 3,500 "
        "new AI texts, plus 28,000 disguised copies using tricks people use to fool detectors, like lookalike letters and "
        "invisible characters.",
        "Second, I trained my own detector on 120,000 examples from the 2023 benchmark, and compared it with two published "
        "detectors and two methods that need no training.",
        "Third, I compared all of them under one fair rule: each detector may wrongly accuse only 5 in 100 human writers. "
        "Under that rule, what share of AI texts does it catch?"]),
    ("A surprise: layout gave the answer away", "1:30", [
        "My first results looked too good, so I looked closer.",
        "Human texts in the benchmark were copied from websites and keep their messy line breaks and spacing. "
        "AI texts come out as one tidy block. A detector can learn \"messy layout means human\" instead of how people write."]),
    ("77% caught without reading a word", "1:50", [
        "To test that, I trained a tiny model that isn't allowed to read any words, only the layout: line breaks, spacing, "
        "quotation marks. It still caught 77% of the AI texts.",
        "So I clean every text the same way first. The layout-only model drops to near chance, and all the results you'll "
        "see are on cleaned text."]),
    ("Main result", "2:15", [
        "Here's the main result. Blue is 2023 models, red is 2026 models.",
        "On 2023 text, my detector catches 98% of AI texts while flagging only 5% of humans. The best published detector "
        "catches 54%.",
        "On the 2026 models, mine drops to 77%, and the others fall to between 15 and 28%."]),
    ("The misses come from two closed models", "2:40", [
        "The open 2026 models are still easy. The two closed ones are hard: Claude Haiku 5.5 is caught 69% of the time and "
        "GPT-6 Luna 64%. They cause almost all the misses."]),
    ("Disguises cost only a few points", "2:55", [
        "Most disguises cost my detector only a few points. Lookalike letters made it flag human text too, and mapping those "
        "letters back to normal ones fixes that."]),
    ("250 new examples close most of the gap", "3:05", [
        "And adding just 250 texts from the 2026 models to training brings it back to about 97%, without hurting the 2023 "
        "results. So the answer is: partly, and detectors need retraining as models change."]),
    ("A score is evidence, never proof", "3:20", [
        "One honest caveat. The 5% false-alarm rate only holds for human text like the training data. On emails, essays "
        "and short posts, the detector calls far more human writing AI. A score is evidence, never proof."]),
    ("Live demo", "3:35", [
        "Now the app. Switch to the screen recording (steps in the demo section below) and say the lines there."]),
    ("Takeaways", "4:15", [
        "Detectors trained on old models can only partly be trusted on new ones, and fair testing matters as much as the "
        "model. Everything, the data, the code and the app, is linked below. Thanks for your time."]),
]

DEMO_STEPS = [
    ("Before recording", [
        f"Open {SPACE} in a browser and wait until the button says \"Analyze\" (the model downloads once, about 30 s).",
        "Zoom the browser to about 125% so text is readable on video. Close other tabs.",
        "Have one short note you wrote yourself ready to paste (40–80 words).",
    ]),
    ("Step 1: human text", [
        "Do: in \"Example text\", choose \"Movie review\". Click Analyze.",
        "Say: \"This page runs the detector inside your browser, so your text never leaves your computer. "
        "Here's a human-written movie review... it reads as human-written.\"",
    ]),
    ("Step 2: AI text", [
        "Do: choose \"Claude Haiku 5.5: news article\". Click Analyze.",
        "Say: \"Now a news article by Claude Haiku 5.5... it reads as AI-written.\"",
    ]),
    ("Step 3: mixed text", [
        "Do: choose \"Mixed: a human news report, then a Claude Haiku 5.5 one\". Click Analyze, scroll to the sentence view.",
        "Say: \"On a text that's half human and half AI, the sentence view highlights where the AI part starts.\" "
        "(Point the mouse at the first highlighted sentence.)",
    ]),
    ("Step 4: short text is refused", [
        "Do: click Clear, paste your own short note. Show the word counter (\"x of 100 words needed\").",
        "Say: \"One honest limit: under 100 words the page refuses to judge, because on short human passages the detector "
        "is usually wrong. I found that by testing it on a note I'd written myself.\"",
    ]),
    ("Then", ["Switch back to the slides for Takeaways."]),
]

WALK = [
    ("Title", "0:00", [
        "Hi, I'm Abdullah Naim. This is the technical walkthrough of my project: do detectors trained on RAID transfer to "
        "2026 models?"]),
    ("Question and pipeline", "0:10", [
        "RAID, from Dugan et al. at ACL 2024, is a benchmark of human and AI text from 11 generators of 2023. "
        "I train a detector on it, build a new 2026 test set with the same prompts, and run published and zero-shot "
        "detectors on the same texts.",
        "Everything is scored with RAID's own metric: the true-positive rate at the threshold that gives 5% false positives "
        "on human text. Every component feeds that one comparison."]),
    ("Code map", "0:50", [
        "The code is in src. raiddet/data streams RAID and splits it 80/10/10 by a hash of the source id, so one source "
        "article never sits in two splits. raiddet/gen builds RAID-2026: prompt builder, provider wrappers, a resumable "
        "parallel runner and cleaning. raiddet/attacks applies RAID's own attack code.",
        "raiddet/detect has my fine-tuning, the sweeps, the zero-shot baselines, the published detectors and text "
        "normalization. raiddet/eval has the metrics and reports. app is the Gradio app, web is the browser demo, and "
        "kaggle/kjob.py runs the GPU jobs."]),
    ("RAID-2026", "1:30", [
        "Same RAID titles and prompt templates, five 2026 generators, and RAID's four decoding settings for the open models.",
        "The engineering was in making generations comparable: length matching, removing chat wrappers like \"Sure! "
        "Here's...\", Markdown headings and italics, refusal filtering, a 40-word minimum and deduplication. Then RAID's "
        "attacks: 8 of 11, since paraphrase, synonym and misspelling need models or resources I did not reproduce. "
        "That gives 3,466 clean texts and 27,728 attacked."]),
    ("ModernBERT-base encoder", "2:30", [
        "My detector is ModernBERT-base: a 22-layer encoder with 149 million parameters. Each layer is self-attention plus "
        "a gated GeGLU feed-forward block, with pre-layer-norm and residual connections.",
        "In attention, every token makes a query, key and value. The weight on token j for token i is the softmax of "
        "q i dot k j over root d, so each token's new representation is a weighted average of the others' values. "
        "ModernBERT alternates global attention every third layer with local 128-token windows, and uses rotary position "
        "embeddings, which rotate q and k by an angle that depends on position, so their dot product depends only on "
        "relative distance.",
        "For classification, the final hidden states are mean-pooled, passed through a small head, and a linear layer gives "
        "two logits: human or AI."]),
    ("LoRA", "3:15", [
        "Fine-tuning all 149 million weights works, 92.0% validation TPR, but gives a 600 megabyte checkpoint.",
        "LoRA freezes each weight matrix W and learns a low-rank update B times A, rank 16, on every linear layer. B starts "
        "at zero, so training starts exactly from the pretrained model. That's 3.4 million trainable parameters, 2.3%, and "
        "a 13 megabyte adapter, at a cost of about 2 points. That trade-off, deployability over 2 points, is my main design "
        "decision."]),
    ("Training loop", "3:45", [
        "The training loop uses AdamW with weight decay, warmup then cosine learning-rate decay, fp16 autocast with a "
        "gradient scaler, gradient clipping at 1.0 and classifier dropout.",
        "Early stopping uses validation TPR at 5% FPR, not loss, because the metric depends on a threshold."]),
    ("Baselines", "4:00", [
        "Two published detectors from the RAID paper's tables, run on my split with my threshold: RoBERTa trained on GPT-2 "
        "output, and RoBERTa trained on ChatGPT answers. My pilot reproduced the paper's GPT-2 detector number: 58.0 vs 59.1.",
        "Zero-shot: Binoculars divides the observer model's log-perplexity by the cross-perplexity between observer and "
        "performer, so it measures how surprising a text is relative to how surprising an LLM would find it. I used a small "
        "Qwen2.5 pair instead of the paper's Falcon-7B, which is why it scores lower than in the paper. Plain perplexity is "
        "the second baseline."]),
    ("The formatting shortcut", "4:45", [
        "This was the key finding. Early results looked too good. shortcut_check.py trains a logistic regression on 14 "
        "surface features with no access to the words. On raw text it gets 77% on RAID and 66% on 2026. The biggest weights "
        "were on newlines, because scraped human text keeps its layout.",
        "After normalization, collapsing whitespace, ASCII quotes and dashes, and stripping zero-width characters, it drops "
        "to 20 and 9%, near chance. So every detector and both demos see normalized text, and the final model was retrained "
        "on it. A model trained on raw text gets 94.9% on raw 2026 text but 41.0% once the layout is removed.",
        "Side effect: normalization undoes three of RAID's attacks, which I report separately instead of counting as "
        "robustness."]),
    ("Experiments", "5:40", [
        "Experiments: the learning-rate by rank sweep picked 3e-4, and rank 16 is within half a point of rank 64 at a "
        "quarter of the parameters. AdamW beat SGD with momentum and Adam with L2 by about 5 points: decoupled weight decay "
        "matters. Across seeds the spread is 0.24, so gaps above half a point are real.",
        "Ablations: frozen backbone 67.7, LoRA 89.9, full fine-tuning 92.0. Removing attacked training texts drops attacked "
        "test TPR from 85.9 to 69.8."]),
    ("Training curves", "6:15", [
        "Here are the curves for the final model: the best checkpoint was at step 4,500 of 6,000, with 94.2% validation TPR."]),
    ("Results", "6:25", [
        "Results. Mine: 97.9% on RAID, dropping to 77.4% on 2026. The best baseline, Binoculars: 62.0 to 27.9. The published "
        "RoBERTa detectors fall to 15 to 17%."]),
    ("Where it fails", "6:45", [
        "Open 2026 models are caught 95 to 99%. Haiku 5.5 at 69% and GPT-6 Luna at 64% cause 97% of the misses. Poetry is "
        "the hardest domain, default decoding the hardest setting.",
        "Homoglyphs make the model flag 70% of attacked human texts, because rare tokens push scores up. The ensemble with "
        "Binoculars adds only 0.3 points on RAID and 0.8 on 2026."]),
    ("Closing the gap", "7:10", [
        "How much 2026 data fixes this? 250 texts bring the 2026 test half to 97%, with RAID unchanged. Leaving one model "
        "out still gives about 97% on it, but training only on the open models leaves Haiku and Luna near 70%. So the "
        "closed models share something the open ones don't."]),
    ("Is it the backbone?", "7:35", [
        "To check whether ModernBERT itself matters, I trained RoBERTa-base with the same recipe. ModernBERT wins by 5.2 "
        "points on clean 2026 text, with a confidence interval of 4.0 to 6.4, and by 16 on attacked text. But it flags more "
        "attacked human text: 11.7 vs 4.6%."]),
    ("False alarms on short text", "7:55", [
        "The biggest weakness is false alarms. Human texts cut to 50 words are called AI 80% of the time, and even at 100 "
        "words it's 37%, while AI text is caught at every length. So both demos refuse under 100 words and warn under 200."]),
    ("False alarms on other human writing", "8:10", [
        "On human writing unlike RAID's it's also high: work emails 70%, Yelp reviews 45%, stories 21%, student essays 99%. "
        "The 5% false-positive rate is a property of RAID's human data, not of the detector."]),
    ("Deployment", "8:25", [
        "Two demos. The Gradio app is the full-precision reference, with a request queue, a cache, error handling, and "
        "logging that stores hashes, not text.",
        "The public demo is a free static Hugging Face Space: the adapter is merged, exported to ONNX with weight-only 8-bit "
        "weights, and runs in the browser. Standard dynamic int8 dropped 2026 TPR from 73 to 55%; weight-only 8-bit agrees "
        "with the full model on 99.5 to 99.9% of decisions. Lesson: measure the compressed model, don't assume it."]),
    ("Challenges and what's next", "8:50", [
        "The hardest parts were the shortcut, free-GPU logistics, and making 2026 generations comparable to 2023 ones.",
        "Next, I'd train on short and informal human writing to cut false alarms, and refresh the training data with each "
        "new model release. Thanks for watching."]),
]


def words(slides):
    return sum(len(" ".join(p).split()) for _, _, p in slides)


def main():
    d = Document()
    st = d.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(13)
    red = RGBColor(0xE3, 0x12, 0x0B)

    def heading(text, lvl):
        d.add_heading(text, lvl)

    heading("RAID-2026 video scripts", 0)
    d.add_paragraph("Read the text under each slide while that slide is on screen. Slides: docs/videos/slides/demo.pdf "
                    "and walkthrough.pdf. Times are approximate starts at about 140 words per minute.")

    for title, slides, pdf in [("Video 1: Demo (3–5 min, no code)", DEMO, "demo.pdf"),
                               ("Video 2: Technical walkthrough (5–10 min)", WALK, "walkthrough.pdf")]:
        heading(title, 1)
        d.add_paragraph(f"{len(slides)} slides in {pdf} - about {words(slides)} spoken words "
                        f"(~{words(slides) / 140:.1f} min)").runs[0].italic = True
        for i, (name, t, paras) in enumerate(slides, 1):
            h = d.add_paragraph()
            r = h.add_run(f"Slide {i} - {name}")
            r.bold, r.font.size = True, Pt(14)
            r2 = h.add_run(f"   {t}")
            r2.font.color.rgb, r2.font.size = red, Pt(11)
            for p in paras:
                d.add_paragraph(p)
            if slides is DEMO and name == "Live demo":
                heading("Screen recording steps (between slides 11 and 12)", 2)
                for step, lines in DEMO_STEPS:
                    q = d.add_paragraph()
                    q.add_run(step).bold = True
                    for line in lines:
                        d.add_paragraph(line, style="List Bullet")
        d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    heading("Recording tips", 1)
    for t in ["Record each video in one take per slide if easier, then join clips; keep the slide visible while talking.",
              "Demo video must show no code. The walkthrough may show the editor (e.g. finetune.py, textnorm.py) on the "
              "code-map and training-loop slides.",
              "After uploading, put both links in README.md (Videos section) and videos/README.md."]:
        d.add_paragraph(t, style="List Bullet")
    d.save(OUT)
    print("wrote", OUT, "demo words", words(DEMO), "walkthrough words", words(WALK))


if __name__ == "__main__":
    main()
