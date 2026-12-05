---
title: RAID-2026 AI Text Detector
emoji: 🔎
colorFrom: gray
colorTo: red
sdk: static
pinned: false
license: mit
short_description: Does a 2023-trained AI-text detector catch 2026 models?
---

# RAID-2026 AI text detector (in-browser demo)

ModernBERT-base fine-tuned with LoRA on the RAID benchmark, then tested on text
from five 2026 models. This Space is static: the model (merged, ONNX, 8-bit
weights) runs in your browser with ONNX Runtime Web, and pasted text is never
sent to a server.

The 8-bit model is a compressed copy (same decision as the full model on 99.5–99.9% of test texts). How closely it matches the
full-precision detector is measured in the project repository
(`results/final/web_model_check.json`), which also has the code, data,
evaluation and a full-precision Gradio app:
https://github.com/Naimy441/CS372_Final_Project_Public
