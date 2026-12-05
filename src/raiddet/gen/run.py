"""Run a generation job file through one provider, in parallel and resumably.

Input:  a jobs parquet (from ``raiddet.gen.build_jobs``) with columns
        job_id, domain, source_id, title, prompt, target_words.
Output: one JSON line per finished job in data/generated/<provider>.jsonl.
        Jobs already in the output are skipped, so a crashed run can be
        restarted with the same command.

Usage:
    python -m raiddet.gen.run --provider claude-haiku-5-5 \
        --jobs data/jobs/jobs_2026.parquet --limit 50 --workers 6

AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from raiddet.gen.providers import get_provider


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open() as f:
        return {json.loads(line)["job_id"] for line in f if line.strip()}


def run_one(provider, job: dict, retries: int = 3) -> dict:
    last_err = None
    for attempt in range(retries):
        try:
            res = provider.generate(job["prompt"])
            return {**job, **res, "model": provider.name, "error": None}
        except Exception as e:  # noqa: BLE001 - log and retry any provider failure
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(5 * 2**attempt)
    return {**job, "text": None, "model": provider.name, "error": last_err}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True)
    ap.add_argument("--jobs", default="data/jobs/jobs_2026.parquet")
    ap.add_argument("--out-dir", default="data/generated")
    ap.add_argument("--limit", type=int, default=None, help="only the first N jobs")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    provider = get_provider(args.provider)
    jobs = pd.read_parquet(args.jobs)
    if args.limit:
        jobs = jobs.head(args.limit)
    out = Path(args.out_dir) / f"{provider.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = done_ids(out)
    todo = [j for j in jobs.to_dict("records") if j["job_id"] not in skip]
    print(f"{provider.name}: {len(todo)} to do, {len(skip)} already done", flush=True)

    lock, n_ok, n_err, t0 = threading.Lock(), 0, 0, time.time()
    with ThreadPoolExecutor(args.workers) as pool, out.open("a") as f:
        futures = [pool.submit(run_one, provider, j) for j in todo]
        for fut in as_completed(futures):
            rec = fut.result()
            with lock:
                if rec["error"]:
                    n_err += 1
                else:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    n_ok += 1
                if (n_ok + n_err) % 10 == 0 or rec["error"]:
                    print(f"ok {n_ok} err {n_err} ({time.time() - t0:.0f}s)"
                          + (f"  last error: {rec['error'][:200]}" if rec["error"] else ""),
                          flush=True)
    print(f"done: ok {n_ok} err {n_err} in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
