# Demo video script (target 4 min, no code)

Audience: someone who has never trained a model. Show slides, the running
app and charts; never the code. Numbers are from `results/final/`. Slides: `slides/demo.pdf`; the
per-slide spoken text and screen-recording steps are in `video_scripts.docx`.
About 620 spoken words: at ~140 words/minute that is about 4.5 minutes,
inside the 3–5 minute limit. Each section lists its approximate length.

---

## 1. The problem (0:00–0:40)

**Slide:** a teacher's desk with an essay and a red "98% AI" stamp.

> Schools and websites now use "AI detectors" to decide whether writing came
> from a person or a chatbot, and a student can be accused of cheating over
> one. But detectors learn from examples, and the best public benchmark, RAID,
> was built from chatbots of 2023. People use 2026 models now. So my question was simple: **do detectors trained on
> 2023 AI writing still catch 2026 AI writing?**

## 2. What I built (0:40–1:30)

**Slide:** three boxes: "New test set" → "Detectors" → "Fair comparison".

> First, I built a new test set, RAID-2026: I gave five current models,
> including Claude Haiku 5.5 and GPT-6 Luna, the same writing tasks the 2023
> benchmark used, from news articles to recipes and poems. That gave about
> 3,500 new AI texts, plus 28,000 disguised copies using the tricks people
> use to fool detectors, like lookalike letters and invisible characters.
>
> Second, I trained my own detector on 120,000 examples from the 2023
> benchmark, and compared it with two published detectors and two methods
> that need no training.
>
> Third, I compared all of them under one fair rule: **each detector may
> wrongly accuse only 5 in 100 human writers.** Under that rule, what share of
> AI texts does it catch?

## 3. A surprise along the way (1:30–2:15)

**Slide:** two paragraphs side by side: a human text with line breaks in odd
places, an AI text in one clean block. Then the bar: "77% caught without
reading a word".

> My first results looked too good, so I tested something: a tiny model that
> isn't allowed to read any words, only the layout: line breaks, spacing,
> quotation marks. It still caught 77% of the AI texts.
>
> The reason: human texts in the benchmark were copied from websites and keep
> their messy line breaks; AI texts come out as one tidy block. A detector can
> learn "messy layout means human" instead of how people write. So I clean
> every text the same way first; the layout-only model drops to near chance,
> and all the results you'll see are on cleaned text.

## 4. The results (2:15–3:15)

**Slide:** headline bar chart (`results/final/headline.png`): each detector,
2023 vs 2026 bars.

> Here's the main result. On 2023 text, my detector catches **98%**
> of AI texts while flagging only 5% of humans. The best published detector
> catches **54%**.
>
> On the 2026 models, mine drops to 77%, and the others fall to 15–28%. The
> open models are still easy; the two closed ones are hard: Claude Haiku 5.5
> is caught 69% of the time and GPT-6 Luna 64%, almost all the misses.
>
> **Slide:** per-model chart and disguise chart.
>
> Most disguises cost my detector only a few points; lookalike letters made
> it flag human text too, and mapping those letters back fixes that. And
> adding just 250 texts from the 2026 models to training brings it back to
> about 97%.
>
> So the answer is: partly, and detectors need retraining as models change. And the 5% false-alarm rate only holds for
> human text like the training data: on emails, essays and short posts the
> detector calls far more human writing AI. A score is evidence, never proof.

## 5. The app (3:15–3:55)

**Screen recording:** the browser demo on Hugging Face.

> This page runs the detector inside your browser, so your text never leaves
> your computer. I'll paste a human-written movie
> review... "reads as human-written". Now a news article by Claude Haiku
> 5.5... "reads as AI-written". On a text that's half human and half AI, the
> sentence view highlights where the AI part starts. One honest limit: under 100 words
> the page refuses to judge, because on short human passages the detector is
> usually wrong. I found that by testing it on a note I'd written myself.

## 6. Close (3:55–4:10)

**Slide:** title, GitHub and Space links.

> Detectors trained on old models can only partly be trusted on new
> ones, and fair testing matters as much as the model. Everything (data, code
> and the app) is linked below. Thanks for watching.
