"""Run GPU jobs on Kaggle (free T4 x2) from the laptop.

Colab's free tier stopped assigning GPUs after ~6 GPU-hours in one day, and
its jobs die when the laptop sleeps. Kaggle runs a pushed script to the end
on its own, and gives two T4s per session, so each job has two "lanes" that
run in parallel, one per GPU.

    python src/kaggle/kjob.py data            # create / update the private dataset
    python src/kaggle/kjob.py push sweeps     # build + start a job (see JOBS)
    python src/kaggle/kjob.py wait sweeps     # poll until finished, then download
    python src/kaggle/kjob.py fetch sweeps    # download outputs -> results/kaggle/<job>/

The job script is generated: the project's GPU scripts (finetune.py,
sweep.py, zeroshot.py) are embedded in it, so changing code never requires a
new dataset version. Data lives in a private Kaggle dataset built from
data/processed/upload/ (see raiddet.data.make_upload).

Credentials: the Kaggle CLI's own token (~/.kaggle/), never read here.
AI-assisted: written with Claude Code (see ATTRIBUTION.md).
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_venv = ROOT / ".venv" / "bin" / "kaggle"
KAGGLE = str(_venv) if _venv.exists() else "kaggle"
BUILD = ROOT / "build" / "kaggle"
DATA_SRC = ROOT / "data" / "processed" / "upload"
DATASET = "raiddet-data"
DETECT = ROOT / "src" / "raiddet" / "detect"
SCRIPTS = {n: DETECT / n for n in ["finetune.py", "sweep.py", "zeroshot.py", "published_detectors.py", "textnorm.py"]}
SCRIPTS["export_onnx.py"] = ROOT / "src" / "app" / "export_onnx.py"

# Each job: lanes run in parallel (lane i gets GPU i); steps in a lane run in order.
# "{DATA}" and "{W}" in env values become the dataset dir and /kaggle/working.
SUB_ENV = {"NO_ZIP": "1"}
JOBS = {
    "smoke": [
        [{"script": "sweep.py", "env": {**SUB_ENV, "SWEEP": "smoke", "RUNS_DIR": "{W}/runs_smoke"}}],
    ],
    "sweeps": [
        [{"script": "sweep.py", "env": {**SUB_ENV, "SWEEP": "optim", "RUNS_DIR": "{W}/runs_optim"}},
         {"script": "sweep.py", "env": {**SUB_ENV, "SWEEP": "seeds", "RUNS_DIR": "{W}/runs_seeds"}}],
        [{"script": "sweep.py", "env": {**SUB_ENV, "SWEEP": "ablate", "RUNS_DIR": "{W}/runs_ablate"}}],
    ],
    "zeroshot": [
        [{"script": "zeroshot.py", "env": {"INPUT": "{DATA}/raid_test.parquet",
                                           "OUTPUT": "{W}/zs_raid_test.parquet", "BATCH": "4"}}],
        [{"script": "zeroshot.py", "env": {"INPUT": "{DATA}/gen2026.parquet",
                                           "OUTPUT": "{W}/zs_gen2026.parquet", "BATCH": "4"}},
         {"script": "zeroshot.py", "env": {"INPUT": "{DATA}/gen2026_attacked.parquet",
                                           "OUTPUT": "{W}/zs_gen2026_attacked.parquet", "BATCH": "4"}}],
    ],
}
PUB = lambda f: {"script": "published_detectors.py", "env": {},  # noqa: E731
                 "args": ["--input", "{DATA}/" + f + ".parquet", "--output", "{W}/pub_" + f + ".parquet"]}
ZS = lambda f: {"script": "zeroshot.py", "env": {"INPUT": "{DATA}/" + f + ".parquet",  # noqa: E731
                                                "OUTPUT": "{W}/zs_" + f + ".parquet", "BATCH": "4"}}
# every baseline on normalized text (textnorm.py; scripts normalize by default)
JOBS["score2026"] = [
    [ZS("raid_test"), PUB("raid_test"), PUB("gen2026"), PUB("gen2026_attacked")],
    [ZS("gen2026"), ZS("gen2026_attacked")],
]
EVAL = "{DATA}/gen2026.parquet,{DATA}/gen2026_attacked.parquet"
# final model (normalized text, LoRA r16) | raw-vs-normalized comparison on a 20k subset
JOBS["main"] = [
    [{"script": "sweep.py", "env": {**SUB_ENV, "SWEEP": "main", "MAIN_NAME": "main_r16", "MAIN_R": "16",
                                    "MAIN_LR": "3e-4", "EVAL_FILES": EVAL, "RUNS_DIR": "{W}/runs_main"}}],
    [{"script": "sweep.py", "env": {**SUB_ENV, "SWEEP": "norm", "EVAL_FILES": EVAL,
                                    "RUNS_DIR": "{W}/runs_norm"}}],
]

JOBS["ablate_ctrl"] = [
    [{"script": "sweep.py", "env": {**SUB_ENV, "SWEEP": "ablate_ctrl", "RUNS_DIR": "{W}/runs_ablate_ctrl"}}],
]

# Does a little 2026 text close the gap? Continue training the final model (1 epoch,
# 24k texts, lr 1e-4) with k clean 2026 pool texts (+3 attacked copies each), or with
# all pool texts but one generator; score on the held-out 2026 test half. Lookalike
# folding (CONFUSABLES=1) is on everywhere; "score_main" is the unchanged model with it.
MAIN_ADAPTER = "/kaggle/input/**/main_r16/model"
ADAPT_EVAL = "{DATA}/gen2026_test.parquet,{DATA}/gen2026_test_attacked.parquet"
ADAPT_BASE = {"INIT_ADAPTER": MAIN_ADAPTER, "LORA_R": "16", "LR": "1e-4", "EPOCHS": "1",
              "EVAL_EVERY": "0", "SCORE_VAL": "0", "CONFUSABLES": "1", "TOTAL_N": "24000",
              "EVAL_FILES": ADAPT_EVAL}
def ADAPT(name, **kw):  # noqa: E302
    env = {**ADAPT_BASE, "OUT": "{W}/adapt/" + name}
    env.update({k.upper(): str(v) for k, v in kw.items()})
    return {"script": "finetune.py", "env": env}
POOL = "{DATA}/gen2026_pool.parquet"
GEN_MODELS = ["Phi-4-mini-instruct", "Qwen3.5-4B", "SmolLM3-3B", "claude-haiku-5-5", "gpt-6-luna"]
JOBS["adapt2026"] = [
    [ADAPT("score_main", epochs=0, eval_files=ADAPT_EVAL + ",{DATA}/gen2026.parquet,{DATA}/gen2026_attacked.parquet"),
     ADAPT("k0", train_n=24000),
     *[ADAPT(f"k{k}_s1", extra_train=POOL, extra_n=k, seed=1) for k in (100, 250, 500)],
     ADAPT("kall", extra_train=POOL, extra_n=0, seed=1),
     ADAPT("loo_" + GEN_MODELS[0], extra_train=POOL, extra_exclude=GEN_MODELS[0], seed=1)],
    [*[ADAPT(f"k{k}_s2", extra_train=POOL, extra_n=k, seed=2) for k in (100, 250, 500)],
     *[ADAPT("loo_" + m, extra_train=POOL, extra_exclude=m, seed=1) for m in GEN_MODELS[1:]]],
]
# follow-up: is it "2026 style" or the closed models teaching each other? train on the
# open models only and test on the closed ones (and the reverse)
OPEN, CLOSED = GEN_MODELS[:3], GEN_MODELS[3:]
JOBS["adapt_groups"] = [
    [ADAPT("open_only", extra_train=POOL, extra_exclude=",".join(CLOSED), seed=1)],
    [ADAPT("closed_only", extra_train=POOL, extra_exclude=",".join(OPEN), seed=1)],
]
# review follow-ups. Lane 0: is the lead over the published detectors the architecture or
# the RAID training data? RoBERTa-base (the published detectors' backbone) trained exactly
# like the final model. Lane 1: second seed for the single-run adaptation results.
JOBS["review"] = [
    [{"script": "finetune.py", "env": {"MODEL": "FacebookAI/roberta-base", "MODE": "lora", "LORA_R": "16",
                                       "LR": "3e-4", "EPOCHS": "2", "EVAL_EVERY": "500", "VAL_N": "4000",
                                       "NORMALIZE": "1", "EVAL_FILES": EVAL,
                                       "OUT": "{W}/runs_roberta/roberta_r16"}}],
    [ADAPT("kall_s2", extra_train=POOL, extra_n=0, seed=2),
     ADAPT("open_only_s2", extra_train=POOL, extra_exclude=",".join(CLOSED), seed=2),
     ADAPT("closed_only_s2", extra_train=POOL, extra_exclude=",".join(OPEN), seed=2),
     ADAPT("loo_claude-haiku-5-5_s2", extra_train=POOL, extra_exclude="claude-haiku-5-5", seed=2),
     ADAPT("loo_gpt-6-luna_s2", extra_train=POOL, extra_exclude="gpt-6-luna", seed=2)],
]
SOURCES_ADAPT = {"adapt2026": ["raiddet-main"], "adapt_groups": ["raiddet-main"], "review": ["raiddet-main"]}

# browser-demo export of the final model (CPU only; reads the `main` job's output)
EXPORT = lambda cmd: {"script": "export_onnx.py", "env": {}, "args": [cmd]}  # noqa: E731
JOBS["export"] = [[EXPORT("merge"), EXPORT("export"), EXPORT("variants"), EXPORT("check")]]
# does the chosen browser model run in onnxruntime-web (the runtime transformers.js uses)?
SCRIPTS["web_runtime_check.py"] = ROOT / "src" / "app" / "web_runtime_check.py"
SCRIPTS["worker.js"] = ROOT / "src" / "web" / "worker.js"   # the page's scoring code
JOBS["webcheck"] = [[{"script": "web_runtime_check.py", "env": {}}]]
# how well do short windows (the demo's sentence view) separate human from AI text?
SCRIPTS["window_calibration.py"] = ROOT / "src" / "app" / "window_calibration.py"
JOBS["windows"] = [[{"script": "window_calibration.py", "env": {}}]]
# false alarms on short text and on human writing outside RAID (src/raiddet/eval/human_fpr.py)
SCRIPTS["human_fpr.py"] = ROOT / "src" / "raiddet" / "eval" / "human_fpr.py"
JOBS["humanfpr"] = [[{"script": "human_fpr.py", "env": {}}]]
CPU_JOBS = {"export", "webcheck", "humanfpr"}
SOURCES = {"export": ["raiddet-main"], "webcheck": ["raiddet-export"], "windows": ["raiddet-export"], "humanfpr": ["raiddet-export"], **SOURCES_ADAPT}  # other jobs' outputs mounted under /kaggle/input

RUNNER = r'''
# Generated by src/kaggle/kjob.py - do not edit by hand.
import base64, glob, json, os, subprocess, sys, threading, time
FILES = json.loads(base64.b64decode("__FILES__"))
LANES = json.loads(base64.b64decode("__LANES__"))
W = "/kaggle/working"
code = os.path.join(W, "code"); os.makedirs(code, exist_ok=True)
for name, src in FILES.items():
    open(os.path.join(code, name), "w").write(src)
hits = glob.glob("/kaggle/input/**/raid_val.parquet", recursive=True)
if not hits:
    sys.exit("dataset not mounted: no raid_val.parquet under /kaggle/input")
DATA = os.path.dirname(hits[0])
print("data dir:", DATA, flush=True)
subprocess.run("pip install -q -U transformers accelerate peft 2>&1 | tail -2", shell=True)
subprocess.run("nvidia-smi --query-gpu=index,name,memory.total --format=csv", shell=True)
status = {}

def run_lane(i, steps):
    for k, step in enumerate(steps):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(i), "DATA_DIR": DATA}
        env.update({a: b.replace("{DATA}", DATA).replace("{W}", W) for a, b in step["env"].items()})
        tag = f"lane{i}.{k}:{step['script']}"
        t0 = time.time()
        with open(os.path.join(W, f"lane{i}_{k}.log"), "w") as log:
            args = [a.replace("{DATA}", DATA).replace("{W}", W) for a in step.get("args", [])]
            p = subprocess.Popen([sys.executable, "-u", os.path.join(code, step["script"]), *args],
                                 env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                log.write(line); log.flush()
                if "it/s]" not in line and "s/it]" not in line:
                    print(f"[{tag}] {line}", end="", flush=True)
            rc = p.wait()
        status[tag] = {"rc": rc, "seconds": round(time.time() - t0)}
        print(f"[{tag}] EXIT {rc} after {time.time() - t0:.0f}s", flush=True)

threads = [threading.Thread(target=run_lane, args=(i, s)) for i, s in enumerate(LANES)]
for t in threads: t.start()
for t in threads: t.join()
json.dump(status, open(os.path.join(W, "job_status.json"), "w"), indent=2)
print("JOB STATUS", json.dumps(status), flush=True)
'''


def kaggle(*args: str, check: bool = True) -> str:
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if check and r.returncode != 0:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{out}")
    return out


def username() -> str:
    import os
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    for line in kaggle("config", "view").splitlines():
        if line.strip().startswith("- username:"):
            return line.split(":", 1)[1].strip()
    sys.exit("no Kaggle username configured")


def data() -> None:
    meta = {"title": "raiddet data", "id": f"{username()}/{DATASET}",
            "licenses": [{"name": "other"}]}
    (DATA_SRC / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    exists = DATASET in kaggle("datasets", "list", "-m", check=False)
    if exists:
        print(kaggle("datasets", "version", "-p", str(DATA_SRC), "-m", "update", "-r", "zip"))
    else:  # private unless --public is given
        print(kaggle("datasets", "create", "-p", str(DATA_SRC), "-r", "zip"))


def push(job: str) -> None:
    user = username()
    files = {n: p.read_text() for n, p in SCRIPTS.items()}
    enc = lambda o: base64.b64encode(json.dumps(o).encode()).decode()  # noqa: E731
    d = BUILD / job
    d.mkdir(parents=True, exist_ok=True)
    (d / "job.py").write_text(RUNNER.replace("__FILES__", enc(files)).replace("__LANES__", enc(JOBS[job])))
    meta = {"id": f"{user}/raiddet-{job}", "title": f"raiddet-{job}", "code_file": "job.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": job not in CPU_JOBS, "enable_internet": True,
            "dataset_sources": [f"{user}/{DATASET}"], "competition_sources": [],
            "kernel_sources": [f"{user}/{k}" for k in SOURCES.get(job, [])]}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    # KAGGLE_ACCEL picks another GPU type (P100 is retired; Kaggle falls back to T4)
    gpu = [] if job in CPU_JOBS else ["--accelerator", os.environ.get("KAGGLE_ACCEL", "NvidiaTeslaT4")]
    print(kaggle("kernels", "push", "-p", str(d), *gpu))


def slug(job: str) -> str:
    """Kaggle turns underscores in a notebook title into dashes."""
    return f"{username()}/raiddet-{job.replace('_', '-')}"


def status(job: str) -> str:
    return kaggle("kernels", "status", slug(job), check=False)


def fetch(job: str) -> None:
    out = ROOT / "results" / "kaggle" / job
    out.mkdir(parents=True, exist_ok=True)
    print(kaggle("kernels", "output", slug(job), "-p", str(out), "-o"))


def wait(job: str, poll: int = 120) -> None:
    while True:
        s = status(job)
        print(time.strftime("%H:%M:%S"), s.splitlines()[-1] if s else "?", flush=True)
        low = s.lower()
        if any(w in low for w in ("complete", "error", "cancel")):
            break
        time.sleep(poll)
    fetch(job)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "data":
        data()
    elif cmd in ("push", "wait", "fetch", "status"):
        {"push": push, "wait": wait, "fetch": fetch, "status": lambda j: print(status(j))}[cmd](sys.argv[2])
    else:
        sys.exit(__doc__)
