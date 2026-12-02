"""Training loop.

Both models go through this identical loop with the same augmentation, the same
epoch budget and the same search budget. If one model were tuned harder than the
other, the comparison would measure tuning effort rather than architecture.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .data import (
    balanced_subset,
    build_transforms,
    class_weights,
    group_split,
    index_dataset,
    make_loader,
)
from .labels import SHARED_CLASSES
from .metrics import core_metrics
from .models import build_model
from .seed import set_seed


# --------------------------------------------------------------------------
def run_epoch(model, loader, criterion, optimizer, device, scaler=None, train=True):
    model.train() if train else model.eval()
    total_loss, n = 0.0, 0
    preds, targets = [], []

    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        with torch.set_grad_enabled(train):
            if scaler is not None and train:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    out = model(x)
                    loss = criterion(out, y)
            else:
                out = model(x)
                loss = criterion(out, y)

        if train:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        total_loss += loss.item() * y.size(0)
        n += y.size(0)
        preds.append(out.detach().argmax(1).cpu().numpy())
        targets.append(y.detach().cpu().numpy())

    y_pred = np.concatenate(preds)
    y_true = np.concatenate(targets)
    stats = core_metrics(y_true, y_pred)
    stats["loss"] = total_loss / max(n, 1)
    return stats


def train_model(cfg: dict) -> dict:
    set_seed(cfg["seed"])
    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data -----------------------------------------------------------
    samples = index_dataset(cfg["train_root"], cfg["train_dataset"])
    if cfg.get("per_class"):
        samples = balanced_subset(samples, cfg["per_class"], seed=cfg["seed"])
    train_s, val_s = group_split(samples, cfg.get("val_fraction", 0.1), cfg["seed"])

    print(f"[data] train={len(train_s)}  val={len(val_s)}  classes={SHARED_CLASSES}")

    train_tf = build_transforms(True, cfg["img_size"], cfg.get("augment", "medium"))
    eval_tf = build_transforms(False, cfg["img_size"])
    train_loader = make_loader(
        train_s, train_tf, cfg["batch_size"], True, cfg.get("num_workers", 2)
    )
    val_loader = make_loader(
        val_s, eval_tf, cfg["batch_size"], False, cfg.get("num_workers", 2)
    )

    # ---- model ----------------------------------------------------------
    model = build_model(
        cfg["model"],
        pretrained=cfg.get("pretrained", True),
        freeze=cfg.get("freeze", "full"),
    ).to(device)

    weights = class_weights(train_s).to(device) if cfg.get("class_weighted", True) else None
    criterion = nn.CrossEntropyLoss(
        weight=weights, label_smoothing=cfg.get("label_smoothing", 0.1)
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None

    # ---- loop -----------------------------------------------------------
    best, best_epoch, patience, history = -1.0, -1, cfg.get("patience", 4), []
    ckpt = out_dir / "best.pt"
    t0 = time.time()

    for epoch in range(cfg["epochs"]):
        tr = run_epoch(model, train_loader, criterion, optimizer, device, scaler, True)
        va = run_epoch(model, val_loader, criterion, None, device, None, False)
        sched.step()

        history.append({"epoch": epoch, "train": tr, "val": va})
        print(
            f"[{epoch + 1:02d}/{cfg['epochs']}] "
            f"train_loss={tr['loss']:.4f} val_macroF1={va['macro_f1']:.4f} "
            f"val_balacc={va['balanced_accuracy']:.4f}"
        )

        if va["macro_f1"] > best:
            best, best_epoch = va["macro_f1"], epoch
            torch.save({"model": model.state_dict(), "cfg": cfg}, ckpt)
        elif epoch - best_epoch >= patience:
            print(f"[early stop] no gain for {patience} epochs")
            break

    result = {
        "config": cfg,
        "best_val_macro_f1": best,
        "best_epoch": best_epoch,
        "minutes": (time.time() - t0) / 60.0,
        "history": history,
        "checkpoint": str(ckpt),
    }
    with open(out_dir / "train_result.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


# --------------------------------------------------------------------------
def load_config(path: str | Path) -> dict:
    import yaml

    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train one model on one dataset.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--out-dir")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for key in ("seed", "epochs", "out_dir"):
        val = getattr(args, key.replace("out_dir", "out_dir"), None)
        if val is not None:
            cfg[key] = val
    if args.out_dir:
        cfg["out_dir"] = args.out_dir

    res = train_model(cfg)
    print(f"\nBest val macro-F1: {res['best_val_macro_f1']:.4f} "
          f"(epoch {res['best_epoch'] + 1}, {res['minutes']:.1f} min)")


if __name__ == "__main__":
    main()
