"""Fine-tune a transformer encoder to tell human from AI text.

Self-contained so it runs on a Colab GPU through ``src/colab/run_job.sh``.
Everything is configured with environment variables, so one script covers the
main model, the hyperparameter sweep, the optimizer comparison and ablations:

    MODEL       HF encoder id                    answerdotai/ModernBERT-base
    MODE        lora | full | frozen             lora
                  lora:   LoRA adapters on all linear layers + new head (PEFT)
                  full:   all weights trained
                  frozen: encoder frozen, only the classifier head trained
    LORA_R      LoRA rank                        16
    LR          peak learning rate               2e-4 (lora/frozen), use ~3e-5 for full
    OPTIM       adamw | adam | sgd               adamw
    WD          weight decay (L2)                0.01
    DROPOUT     classifier-head dropout          0.1
    EPOCHS      max epochs                       2
    BATCH       batch size                       32
    MAX_LEN     tokens per text                  256
    TRAIN_N     subsample train set (0 = all)    0
    TRAIN_ATTACKS  all | none (drop attacked texts from training)   all
    NORMALIZE   1 = normalize text (textnorm.py), 0 = raw   1
    EVAL_BOTH   1 = also score test/eval files with the other text form   0
                (suffix __raw when NORMALIZE=1, __norm when NORMALIZE=0)
    EVAL_EVERY  steps between validation passes  500
    PATIENCE    early-stop after N evals w/o gain 3
    VAL_N       validation texts used during training 4000
    EVAL_FILES  extra parquet files to score at the end (comma list)
    OUT         output dir                       /content/out
  Adapting the final model to 2026 text (JOBS["adapt2026"]):
    INIT_ADAPTER   LoRA adapter dir to start from (glob allowed); EPOCHS=0 = score only
    EXTRA_TRAIN    pool of extra AI texts (gen2026_pool.parquet, from raiddet.data.split2026)
    EXTRA_N        clean pool texts to use (0 = all), each with EXTRA_ATTACKS random attacked copies
    EXTRA_ATTACKS  attacked copies per clean text                        3
    EXTRA_EXCLUDE  generators left out of the pool (comma list; leave-one-model-out)
    TOTAL_N        fixed training-set size: RAID sample + extra AI texts + as many
                   extra RAID human texts (keeps classes balanced, same steps every run)
    EVAL_EVERY=0   no validation during training; the final weights are kept
    SCORE_VAL=0    do not score the full validation set at the end

Inputs on the VM: /content/raid_train.parquet, /content/raid_val.parquet,
/content/raid_test.parquet (from ``raiddet.data.make_splits``).

Outputs in OUT: config.json, history.json (loss / val metrics per eval),
scores_<name>.parquet for val, test and every EVAL_FILES entry, and the
trained weights (LoRA adapter + head, or head only) in OUT/model/.

Score convention: higher = more likely AI (softmax probability of class 1).

AI-assisted: written with Claude Code (see ATTRIBUTION.md). The training loop
structure (AMP, clipping, scheduler, early stopping) follows the course's
PyTorch homework patterns.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:  # same folder on Kaggle/Colab; package import when run with -m locally
    from textnorm import enabled as normalize_enabled, maybe_normalize, normalize
except ImportError:
    from raiddet.detect.textnorm import enabled as normalize_enabled, maybe_normalize, normalize


def env(name: str, default, cast=str):
    v = os.environ.get(name)
    return cast(v) if v not in (None, "") else default


CFG = {
    "model": env("MODEL", "answerdotai/ModernBERT-base"),
    "mode": env("MODE", "lora"),
    "lora_r": env("LORA_R", 16, int),
    "lr": env("LR", 2e-4, float),
    "optim": env("OPTIM", "adamw"),
    "wd": env("WD", 0.01, float),
    "dropout": env("DROPOUT", 0.1, float),
    "epochs": env("EPOCHS", 2, int),
    "batch": env("BATCH", 32, int),
    "max_len": env("MAX_LEN", 256, int),
    "train_n": env("TRAIN_N", 0, int),
    "train_attacks": env("TRAIN_ATTACKS", "all"),
    "eval_every": env("EVAL_EVERY", 500, int),
    "patience": env("PATIENCE", 3, int),
    "val_n": env("VAL_N", 4000, int),
    "eval_files": env("EVAL_FILES", ""),
    "normalize": normalize_enabled(),          # NORMALIZE=0 -> raw text (early sweeps)
    "eval_both": env("EVAL_BOTH", "0") == "1",  # also score test/eval files the other way (raw<->normalized)
    "out": env("OUT", "/content/out"),
    "init_adapter": env("INIT_ADAPTER", ""),
    "extra_train": env("EXTRA_TRAIN", ""),
    "extra_n": env("EXTRA_N", 0, int),
    "extra_attacks": env("EXTRA_ATTACKS", 3, int),
    "extra_exclude": env("EXTRA_EXCLUDE", ""),
    "total_n": env("TOTAL_N", 0, int),
    "score_val": env("SCORE_VAL", "1") == "1",
    "confusables": os.environ.get("CONFUSABLES", "0") == "1",
    "seed": env("SEED", 372, int),
    "data_dir": env("DATA_DIR", "/content"),
    "device": env("DEVICE", "cuda" if torch.cuda.is_available() else "cpu"),
    "warmup_frac": 0.06,
    "clip": 1.0,
}


def amp():
    """fp16 autocast on CUDA (mixed precision); a no-op elsewhere."""
    return torch.autocast("cuda", dtype=torch.float16, enabled=CFG["device"] == "cuda")


# ----------------------------------------------------------------- data
class TextDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int]):
        self.texts, self.labels = texts, labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i], self.labels[i]


def make_collate(tok, max_len: int):
    def collate(batch):
        texts, labels = zip(*batch)
        enc = tok(list(texts), truncation=True, max_length=max_len, padding=True,
                  return_tensors="pt")
        enc["labels"] = torch.tensor(labels)
        return enc
    return collate


def loader(df: pd.DataFrame, tok, shuffle: bool, batch: int, norm: bool | None = None) -> DataLoader:
    """norm=None follows NORMALIZE; True/False forces normalized / raw text."""
    texts = df["generation"].tolist()
    if norm is None:
        texts = maybe_normalize(texts)
    elif norm:
        texts = [normalize(t) for t in texts]
    ds = TextDataset(texts, df["label"].astype(int).tolist())
    workers = 2 if CFG["device"] == "cuda" else 0  # macOS spawn cannot pickle the collate closure
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers,
                      collate_fn=make_collate(tok, CFG["max_len"]))


# ---------------------------------------------------------------- model
def build_model():
    model = AutoModelForSequenceClassification.from_pretrained(
        CFG["model"], num_labels=2, classifier_dropout=CFG["dropout"]
    ) if "ModernBERT" in CFG["model"] else AutoModelForSequenceClassification.from_pretrained(
        CFG["model"], num_labels=2
    )
    mode = CFG["mode"]
    if mode == "lora":
        from peft import LoraConfig, TaskType, get_peft_model
        lcfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=CFG["lora_r"],
                          lora_alpha=2 * CFG["lora_r"], lora_dropout=0.1,
                          target_modules="all-linear")
        model = get_peft_model(model, lcfg)
    elif mode == "frozen":
        head_words = ("classifier", "score", "head", "pooler")
        for name, p in model.named_parameters():
            p.requires_grad = any(w in name for w in head_words)
    elif mode != "full":
        raise ValueError(f"unknown MODE {mode}")
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable params {n_train:,} / {n_all:,} ({100 * n_train / n_all:.2f}%)", flush=True)
    return model.to(CFG["device"]), n_train, n_all


def make_optimizer(model):
    params = [p for p in model.parameters() if p.requires_grad]
    if CFG["optim"] == "adamw":
        return torch.optim.AdamW(params, lr=CFG["lr"], weight_decay=CFG["wd"])
    if CFG["optim"] == "adam":  # L2 added to the gradient (classic Adam + L2)
        return torch.optim.Adam(params, lr=CFG["lr"], weight_decay=CFG["wd"])
    if CFG["optim"] == "sgd":
        return torch.optim.SGD(params, lr=CFG["lr"], momentum=0.9, weight_decay=CFG["wd"])
    raise ValueError(CFG["optim"])


def warmup_cosine(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


# ----------------------------------------------------------------- eval
@torch.inference_mode()
def predict(model, dl) -> np.ndarray:
    model.eval()
    out = []
    for b in dl:
        b = {k: v.to(CFG["device"]) for k, v in b.items() if k != "labels"}
        with amp():
            logits = model(**b).logits.float()
        out.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
    model.train()
    return np.concatenate(out)


def val_metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    human, ai = scores[labels == 0], scores[labels == 1]
    thr = np.quantile(human, 0.95, method="higher")
    return {"auroc": float(roc_auc_score(labels, scores)),
            "tpr@5%fpr": float((ai > thr).mean()), "threshold": float(thr)}


# ---------------------------------------------------------------- main
def main() -> None:
    random.seed(CFG["seed"]); np.random.seed(CFG["seed"]); torch.manual_seed(CFG["seed"])
    out = Path(CFG["out"]); out.mkdir(parents=True, exist_ok=True)

    d = Path(CFG["data_dir"])
    # the training set may be split into parts (raid_train_0.parquet, ...) to fit Colab uploads
    train = pd.concat([pd.read_parquet(p) for p in sorted(d.glob("raid_train*.parquet"))],
                      ignore_index=True)
    val = pd.read_parquet(d / "raid_val.parquet")
    test = pd.read_parquet(d / "raid_test.parquet")
    if CFG["device"] != "cuda":  # local smoke test: keep it tiny
        val, test = val.head(64), test.head(64)
    if CFG["train_attacks"] == "none":
        train = train[train["attack"] == "none"]
    if CFG["extra_train"]:
        train = with_extra(train)
    elif CFG["train_n"]:
        train = train.sample(min(CFG["train_n"], len(train)), random_state=CFG["seed"])
    val_small = val.sample(min(CFG["val_n"], len(val)), random_state=CFG["seed"])
    print(f"train {len(train):,}  val(during training) {len(val_small):,}", flush=True)

    tok = AutoTokenizer.from_pretrained(CFG["model"])
    model, n_train, n_all = build_model()
    if CFG["init_adapter"]:
        import glob
        CFG["init_adapter"] = sorted(glob.glob(CFG["init_adapter"], recursive=True))[0]
        load_best(model, Path(CFG["init_adapter"]))
        print("started from", CFG["init_adapter"], flush=True)
    CFG.update(trainable_params=n_train, total_params=n_all, n_train_texts=len(train))
    (out / "config.json").write_text(json.dumps(CFG, indent=2))

    train_dl = loader(train, tok, shuffle=True, batch=CFG["batch"])
    val_dl = loader(val_small, tok, shuffle=False, batch=CFG["batch"] * 2)
    opt = make_optimizer(model)
    total = CFG["epochs"] * len(train_dl)
    warmup = int(CFG["warmup_frac"] * total)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_cosine(s, total, warmup))
    scaler = torch.amp.GradScaler("cuda", enabled=CFG["device"] == "cuda")
    loss_fn = nn.CrossEntropyLoss()

    history, best, bad, step, t0 = [], -1.0, 0, 0, time.time()
    run_loss, steps_since, stop = 0.0, 0, False
    model.train()
    for epoch in range(CFG["epochs"]):
        for b in train_dl:
            b = {k: v.to(CFG["device"]) for k, v in b.items()}
            labels = b.pop("labels")
            with amp():
                loss = loss_fn(model(**b).logits.float(), labels)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["clip"])
            scaler.step(opt); scaler.update(); sched.step()
            run_loss += loss.item(); step += 1; steps_since += 1

            if not CFG["eval_every"]:
                if step == total:
                    save(model, out / "model")
                continue
            if step % CFG["eval_every"] == 0 or step == total:
                vs = predict(model, val_dl)
                m = val_metrics(vs, val_small["label"].to_numpy())
                rec = {"step": step, "epoch": round(step / len(train_dl), 3),
                       "train_loss": run_loss / steps_since, "lr": sched.get_last_lr()[0],
                       "elapsed_s": round(time.time() - t0), **m}
                history.append(rec); run_loss, steps_since = 0.0, 0
                print(json.dumps(rec), flush=True)
                (out / "history.json").write_text(json.dumps(history, indent=1))
                if m["tpr@5%fpr"] > best:  # early stopping on the project metric
                    best, bad = m["tpr@5%fpr"], 0
                    save(model, out / "model")
                else:
                    bad += 1
                    if bad >= CFG["patience"]:
                        print(f"early stop at step {step}", flush=True)
                        stop = True
                        break
        if stop:
            break

    if total:
        load_best(model, out / "model")
    train_time = time.time() - t0
    files = {"val": val, "test": test} if CFG["score_val"] else {"test": test}
    for f in filter(None, CFG["eval_files"].split(",")):
        files[Path(f).stem] = pd.read_parquet(f)
    timing = {}
    jobs = [(n, df, None) for n, df in files.items()]
    if CFG["eval_both"]:  # same model, the other text form (shortcut check)
        other = not CFG["normalize"]
        jobs += [(n + ("__norm" if other else "__raw"), df, other)
                 for n, df in files.items() if n != "val"]
    for name, df, norm in jobs:
        tb = time.time()
        s = predict(model, loader(df, tok, shuffle=False, batch=CFG["batch"] * 2, norm=norm))
        timing[name] = {"n": len(df), "seconds": round(time.time() - tb, 1),
                        "texts_per_s": round(len(df) / (time.time() - tb), 1)}
        keep = [c for c in ["id", "label", "model", "domain", "attack", "source", "source_id", "decoding"] if c in df]
        df[keep].assign(score=s).to_parquet(out / f"scores_{name}.parquet", index=False)
        print(f"scored {name}: {timing[name]}", flush=True)
    summary = {"best_val_tpr@5%fpr": best, "train_seconds": round(train_time), "steps": step,
               "inference": timing}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


def with_extra(train: pd.DataFrame) -> pd.DataFrame:
    """RAID sample + extra 2026 AI texts + the same number of extra RAID humans, TOTAL_N rows."""
    rng = np.random.default_rng(CFG["seed"])
    pool = pd.read_parquet(CFG["extra_train"])
    if CFG["extra_exclude"]:
        pool = pool[~pool["model"].isin(CFG["extra_exclude"].split(","))]
    base = pool.loc[pool["attack"] == "none", "id"].to_numpy()
    if CFG["extra_n"]:
        base = rng.choice(base, size=min(CFG["extra_n"], len(base)), replace=False)
    att = pool[(pool["attack"] != "none") & pool["base_id"].isin(base)]
    att = att.groupby("base_id", group_keys=False).apply(
        lambda g: g.sample(min(CFG["extra_attacks"], len(g)), random_state=CFG["seed"]))
    extra = pd.concat([pool[pool["id"].isin(base)], att])[["generation", "label", "model", "attack"]]
    n_extra = len(extra)
    humans = train[train["label"] == 0].sample(n_extra, random_state=CFG["seed"])
    rest = train.drop(humans.index)
    n_raid = CFG["total_n"] - 2 * n_extra
    if n_raid < 0:
        raise ValueError(f"TOTAL_N {CFG['total_n']} < 2 x {n_extra} extra texts")
    mix = pd.concat([rest.sample(n_raid, random_state=CFG["seed"]), humans, extra], ignore_index=True)
    CFG.update(extra_clean_texts=int(len(base)), extra_rows=n_extra)
    print(f"extra 2026: {len(base)} clean + {n_extra - len(base)} attacked; "
          f"+{n_extra} RAID humans; RAID sample {n_raid}; total {len(mix)}", flush=True)
    return mix


def save(model, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if CFG["mode"] == "lora":
        model.save_pretrained(path)  # adapter + head only (PEFT modules_to_save)
    else:
        trainable = {k: v.detach().cpu() for k, v in model.state_dict().items()
                     if CFG["mode"] == "full" or any(w in k for w in ("classifier", "score", "head", "pooler"))}
        torch.save(trainable, path / "weights.pt")


def load_best(model, path: Path) -> None:
    if CFG["mode"] == "lora":
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(str(path / "adapter_model.safetensors")))
    else:
        model.load_state_dict(torch.load(path / "weights.pt"), strict=False)


if __name__ == "__main__":
    main()
