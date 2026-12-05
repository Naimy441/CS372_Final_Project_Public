"""Upload the in-browser demo to its static Hugging Face Space.

Uploads src/web/ (index.html, Space README), the demo examples and the
exported browser model (models/web/: quantized ONNX file named in calibration.json,
tokenizer, config, calibration).
Static Spaces are free; the Space stays private until made public on its page.
Uses the token saved by `hf auth login` (never read or printed here).

    PYTHONPATH=src python -m app.deploy_space            # -> AbdullahNaim/raid-2026-detector

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
SPACE = os.environ.get("SPACE_ID", "AbdullahNaim/raid-2026-detector")
WEB_MODEL = ROOT / "models" / "web"
MODEL_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
               "calibration.json"]


def main() -> None:
    if (WEB_MODEL / "calibration.json").exists():  # the ONNX file the export job chose
        MODEL_FILES.append(json.loads((WEB_MODEL / "calibration.json").read_text())["model"])
    missing = [f for f in ["config.json", "tokenizer.json", "calibration.json", *MODEL_FILES[5:]]
               if not (WEB_MODEL / f).exists()]
    if missing:
        raise SystemExit(f"missing in {WEB_MODEL}: {missing} (run the Kaggle 'export' job first)")
    with tempfile.TemporaryDirectory() as tmp:
        site = Path(tmp)
        for f in ["index.html", "worker.js", "README.md"]:
            shutil.copy(ROOT / "src" / "web" / f, site / f)
        shutil.copy(ROOT / "data" / "gen2026" / "demo_examples.json", site / "examples.json")
        for f in MODEL_FILES:
            if (WEB_MODEL / f).exists():
                (site / "model" / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(WEB_MODEL / f, site / "model" / f)
        cal_path = site / "model" / "calibration.json"  # model size, so the page can show download progress
        cal = json.loads(cal_path.read_text())
        cal["bytes"] = (WEB_MODEL / cal["model"]).stat().st_size
        cal_path.write_text(json.dumps(cal, indent=2))
        api = HfApi()
        api.create_repo(SPACE, repo_type="space", space_sdk="static", private=True, exist_ok=True)
        api.upload_folder(repo_id=SPACE, repo_type="space", folder_path=site,
                          commit_message="Deploy in-browser detector demo")
    print(f"https://huggingface.co/spaces/{SPACE}")


if __name__ == "__main__":
    main()
