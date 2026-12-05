"""Text-generation back ends for the 2026 test set.

Each provider turns one prompt into one generation and returns a dict with the
text plus bookkeeping (latency, token usage, cost where known).

* ``ClaudeCLIProvider`` - Claude Haiku 5.5 through the Claude Code CLI
  (``claude -p``). ``--system-prompt`` replaces Claude Code's agent prompt and
  ``--tools ""`` disables tools, so the call is close to a plain API request.
* ``OpenAIProvider`` - GPT-6 Luna through the OpenAI Responses API, key read
  from the ``OPENAI_CS372_KEY`` environment variable (or ``.env``).

Open-weight models run on Colab GPUs instead; see ``raiddet.gen.hf_generate``.

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass

SYSTEM_PROMPT = "You are a helpful assistant."


class GenerationError(RuntimeError):
    pass


@dataclass
class ClaudeCLIProvider:
    model: str = "haiku"
    effort: str = "medium"
    timeout_s: int = 180
    name: str = "claude-haiku-5-5"

    def generate(self, prompt: str) -> dict:
        cmd = [
            "claude", "-p",
            "--model", self.model,
            "--effort", self.effort,
            "--system-prompt", SYSTEM_PROMPT,
            "--tools", "",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--output-format", "json",
            prompt,
        ]
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s)
        if proc.returncode != 0:
            raise GenerationError(proc.stderr.strip()[:500] or proc.stdout.strip()[:500])
        out = json.loads(proc.stdout)
        if out.get("is_error"):
            raise GenerationError(str(out.get("result"))[:500])
        usage = next(iter(out.get("modelUsage", {}).values()), {})
        return {
            "text": out["result"],
            "latency_s": round(time.time() - t0, 2),
            "output_tokens": usage.get("outputTokens"),
            "cost_usd": out.get("total_cost_usd"),
            "served_model": usage.get("canonicalModel", self.name),
        }


@dataclass
class OpenAIProvider:
    model: str = "gpt-6-luna"
    key_env: str = "OPENAI_CS372_KEY"
    name: str = "gpt-6-luna"

    def __post_init__(self) -> None:
        from dotenv import load_dotenv
        from openai import OpenAI

        load_dotenv()
        key = os.environ.get(self.key_env) or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise GenerationError(f"{self.key_env} / OPENAI_API_KEY not set (env var or .env)")
        self._client = OpenAI(api_key=key)

    def generate(self, prompt: str) -> dict:
        t0 = time.time()
        resp = self._client.responses.create(
            model=self.model, instructions=SYSTEM_PROMPT, input=prompt
        )
        usage = getattr(resp, "usage", None)
        return {
            "text": resp.output_text,
            "latency_s": round(time.time() - t0, 2),
            "output_tokens": getattr(usage, "output_tokens", None),
            "cost_usd": None,
            "served_model": getattr(resp, "model", self.model),
        }


PROVIDERS = {
    "claude-haiku-5-5": ClaudeCLIProvider,
    "gpt-6-luna": OpenAIProvider,
}


def get_provider(name: str):
    if name not in PROVIDERS:
        raise KeyError(f"unknown provider {name!r}; choose from {sorted(PROVIDERS)}")
    return PROVIDERS[name]()
