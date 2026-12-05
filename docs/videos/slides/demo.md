---
marp: true
theme: editorial
paginate: true
footer: "RAID-2026 - Abdullah Naim - COMPSCI 372"
---

<!-- _class: title -->
<!-- _paginate: false -->
<!-- _footer: "" -->

### COMPSCI 372 final project - demo
# Do AI detectors trained on 2023 chatbots catch 2026 ones?

Abdullah Naim

---

<!-- _class: split -->

## AI detectors decide real things

<div>

- Schools and websites use them to judge who wrote a text
- They learn from examples
- The standard benchmark, **RAID**, uses chatbots from **2023**
- People use **2026** models now

<p class="lead" style="margin-top:28px"><strong>Do detectors trained on 2023 AI writing still catch 2026 AI writing?</strong></p>
</div>

![w:430](img/problem.png)

---

## What I built

<div class="cols3">
<div>
<h3>1 - New test set</h3>
<p class="k">3,466</p>
<p>texts from 5 current models (incl. Claude Haiku 5.5, GPT-6 Luna) on RAID's own writing tasks</p>
<p><em>+ 27,728 disguised copies</em></p>
</div>
<div>
<h3>2 - Detectors</h3>
<p class="k">120,000</p>
<p>2023 examples to train my own detector</p>
<p><em>vs 2 published detectors + 2 methods that need no training</em></p>
</div>
<div>
<h3>3 - Fair comparison</h3>
<p class="k">5 in 100</p>
<p>human writers may be wrongly flagged, for every detector</p>
<p><em>then: what share of AI texts is caught?</em></p>
</div>
</div>

---

## A surprise: layout gave the answer away

<div class="cols">
<div>
<h3>Human (copied from a website)</h3>
<div class="sample">The council voted on Tuesday
to delay the project, citing
cost overruns.  Residents had
complained for months about
"noise and dust" near the site.</div>
</div>
<div>
<h3>AI (straight from the model)</h3>
<div class="sample ai">The council voted on Tuesday to delay the project, citing cost overruns. Residents had complained for months about noise and dust near the site, and several spoke at the meeting.</div>
</div>
</div>

<p style="margin-top:28px">A detector can learn <strong>"messy layout = human"</strong> instead of how people write.</p>

---

## 77% caught without reading a word

![h:430](img/shortcut.png)

<p class="note">A model that sees only line breaks, spacing and quote marks. After I clean every text the same way, it falls to near chance, and every result from here on uses cleaned text.</p>

---

## Main result

![h:455](img/headline.png)

---

## The misses come from two closed models

![h:400](img/per_model.png)

<p class="note">Open 2026 models are still easy. Claude Haiku 5.5 and GPT-6 Luna cause 97% of the misses.</p>

---

## Disguises cost only a few points

![h:430](img/disguises.png)

<p class="note">Lookalike letters make it flag human text too; mapping those letters back to normal ones fixes it.</p>

---

## 250 new examples close most of the gap

![h:430](img/amount.png)

---

## A score is evidence, never proof

![h:400](img/false_corpora.png)

<p class="note">The 5% false-alarm rate only holds for human text like the training data. Short and informal writing is often called AI.</p>

---

<!-- _class: big -->

### Live demo
# Try it in your browser

The detector runs on your own computer: your text is never sent anywhere.

<a href="https://huggingface.co/spaces/AbdullahNaim/raid-2026-detector">huggingface.co/spaces/AbdullahNaim/raid-2026-detector</a>

---

<!-- _class: title -->
<!-- _footer: "" -->

## Takeaways

- Detectors trained on old models only **partly** transfer to new ones
- They need retraining as models change, and a little new data goes a long way
- Fair testing (same threshold, cleaned text) matters as much as the model

<p style="margin-top:30px">Code and data: <a href="https://github.com/Naimy441/CS372_Final_Project_Public">github.com/Naimy441/CS372_Final_Project_Public</a><br>
Demo: <a href="https://huggingface.co/spaces/AbdullahNaim/raid-2026-detector">huggingface.co/spaces/AbdullahNaim/raid-2026-detector</a></p>

<p style="margin-top:24px">Thanks for your time.</p>
