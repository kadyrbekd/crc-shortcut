"""Evaluation, cross-dataset transfer, and the shortcut ablations.

This is where the project's actual claims are produced:

1. internal validation score (reported only as a leakage-inflated reference)
2. external-cohort score (the headline number)
3. cross-dataset score - train on cohort A, test on cohort B
4. retention under grayscale and stain perturbation (the shortcut measurement)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import (
    balanced_subset,
    build_transforms,
    group_split,
    index_dataset,
    make_loader,
)
from .labels import SHARED_CLASSES
from .metrics import (
    confusion,
    core_metrics,
    generalisation_gap,
    per_class_report,
    retention_ratio,
    select_abstention_threshold,
)
from .models import build_model, count_macs, count_params, measure_throughput
from .seed import set_seed


@torch.no_grad()
def predict(model, loader, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_true, probabilities)."""
    model.eval().to(device)
    probs, targets = [], []
    for x, y in loader:
        out = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(out, dim=1).cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(targets), np.concatenate(probs)


def internal_val_samples(train_cfg: dict) -> list:
    """Rebuild the exact validation split the model was early-stopped on.

    Re-indexing the training directory would evaluate on the training patches
    too, which inflates the internal score and therefore *understates* the
    generalisation gap — the one number this project exists to report. So the
    split is reconstructed deterministically from the training config: same
    seed, same balanced subset, same group split.
    """
    samples = index_dataset(train_cfg["train_root"], train_cfg["train_dataset"])
    if train_cfg.get("per_class"):
        samples = balanced_subset(samples, train_cfg["per_class"], seed=train_cfg["seed"])
    _, val = group_split(samples, train_cfg.get("val_fraction", 0.1), train_cfg["seed"])
    return val


def evaluate_samples(model, samples, img_size, batch_size, perturbation,
                     device, num_workers=2) -> dict:
    """Same as evaluate_on, but for an explicit sample list."""
    tf = build_transforms(False, img_size, perturbation=perturbation)
    loader = make_loader(samples, tf, batch_size, False, num_workers)
    y_true, probs = predict(model, loader, device)
    y_pred = probs.argmax(1)
    return {
        "n": int(len(y_true)),
        "perturbation": perturbation,
        "metrics": core_metrics(y_true, y_pred),
        "per_class": per_class_report(y_true, y_pred),
        "confusion": confusion(y_true, y_pred).tolist(),
        "_y_true": y_true,
        "_probs": probs,
    }


def load_checkpoint(path: str | Path, device: str):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]
    model = build_model(cfg["model"], pretrained=False, freeze="full")
    model.load_state_dict(ckpt["model"])
    return model, cfg


def evaluate_on(
    model, root: str, dataset: str, img_size: int, batch_size: int,
    perturbation: str, device: str, num_workers: int = 2,
) -> dict:
    samples = index_dataset(root, dataset)
    tf = build_transforms(False, img_size, perturbation=perturbation)
    loader = make_loader(samples, tf, batch_size, False, num_workers)
    y_true, probs = predict(model, loader, device)
    y_pred = probs.argmax(1)

    return {
        "n": int(len(y_true)),
        "perturbation": perturbation,
        "metrics": core_metrics(y_true, y_pred),
        "per_class": per_class_report(y_true, y_pred),
        "confusion": confusion(y_true, y_pred).tolist(),
        "_y_true": y_true,
        "_probs": probs,
    }


def run_evaluation(cfg: dict) -> dict:
    set_seed(cfg.get("seed", 0))
    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    model, train_cfg = load_checkpoint(cfg["checkpoint"], device)
    img_size = train_cfg["img_size"]
    bs = cfg.get("batch_size", 64)
    nw = cfg.get("num_workers", 2)

    report: dict = {
        "checkpoint": cfg["checkpoint"],
        "model": train_cfg["model"],
        "trained_on": train_cfg["train_dataset"],
        "device": device,
        "cohorts": {},
        "shortcut": {},
    }

    # ---- internal validation: the ACTUAL held-out split ---------------
    # Reconstructed from the training config, never by re-indexing the training
    # directory (that would include the training patches themselves).
    if cfg.get("include_internal_val", True):
        val_s = internal_val_samples(train_cfg)
        res = evaluate_samples(model, val_s, img_size, bs, "none", device, nw)
        sel = select_abstention_threshold(
            res["_y_true"], res["_probs"],
            cfg.get("target_accuracy", 0.97), cfg.get("max_abstain", 0.10),
        )
        report["abstention"] = sel
        report["abstention_chosen_on"] = "internal_val"
        res.pop("_y_true"), res.pop("_probs")
        report["cohorts"]["internal_val"] = res
        print(f"[{'internal_val':16s}] macro-F1={res['metrics']['macro_f1']:.4f} "
              f"bal-acc={res['metrics']['balanced_accuracy']:.4f} (n={res['n']}) "
              f"<- leakage-inflated reference, not the result")

    # ---- every held-out cohort, clean ---------------------------------
    for name, spec in cfg["cohorts"].items():
        if name == "internal_val":
            continue  # handled above, from the real split
        res = evaluate_on(
            model, spec["root"], spec["dataset"], img_size, bs, "none", device, nw
        )
        res.pop("_y_true"), res.pop("_probs")
        report["cohorts"][name] = res
        print(f"[{name:16s}] macro-F1={res['metrics']['macro_f1']:.4f} "
              f"bal-acc={res['metrics']['balanced_accuracy']:.4f} (n={res['n']})")

    # ---- generalisation gaps ------------------------------------------
    internal = report["cohorts"].get("internal_val", {}).get("metrics", {})
    if internal:
        report["gaps"] = {}
        for name, res in report["cohorts"].items():
            if name == "internal_val":
                continue
            report["gaps"][name] = generalisation_gap(
                internal["macro_f1"], res["metrics"]["macro_f1"]
            )
            print(f"[gap] internal -> {name}: {report['gaps'][name]:+.2f} points")

    # ---- shortcut ablations -------------------------------------------
    target = cfg.get("shortcut_cohort", "external")
    if target in cfg["cohorts"]:
        spec = cfg["cohorts"][target]
        base = report["cohorts"][target]["metrics"]["macro_f1"]
        for pert in ("grayscale", "stain"):
            res = evaluate_on(
                model, spec["root"], spec["dataset"], img_size, bs, pert, device, nw
            )
            res.pop("_y_true"), res.pop("_probs")
            ratio = retention_ratio(base, res["metrics"]["macro_f1"])
            report["shortcut"][pert] = {
                "macro_f1": res["metrics"]["macro_f1"],
                "retention_ratio": ratio,
            }
            print(f"[shortcut] {pert:10s} macro-F1={res['metrics']['macro_f1']:.4f} "
                  f"retention={ratio:.3f}")

    # ---- efficiency ----------------------------------------------------
    # Never let a measurement failure cost a completed evaluation: the accuracy
    # numbers above are the expensive part and must be saved either way.
    try:
        report["efficiency"] = {
            **count_params(model),
            "macs_millions": count_macs(model, img_size),
            **measure_throughput(model, img_size, device=device),
        }
    except Exception as exc:  # noqa: BLE001 - report it, do not lose the run
        report["efficiency"] = {
            "error": f"{type(exc).__name__}: {exc}",
            "note": "Accuracy results above are unaffected. Re-measure with "
                    "`python -m src.benchmark`.",
        }
        print(f"[warn] efficiency measurement failed ({type(exc).__name__}); "
              f"results still saved. Run `python -m src.benchmark` for these.")

    out = Path(cfg["out_json"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[saved] {out}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a checkpoint on all cohorts.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint")
    ap.add_argument("--out-json")
    args = ap.parse_args()

    from .train import load_config

    cfg = load_config(args.config)
    if args.checkpoint:
        cfg["checkpoint"] = args.checkpoint
    if args.out_json:
        cfg["out_json"] = args.out_json
    run_evaluation(cfg)


if __name__ == "__main__":
    main()
