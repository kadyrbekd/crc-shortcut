from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier

from .data import Sample, balanced_subset, group_split, index_dataset
from .labels import SHARED_CLASSES
from .metrics import confusion, core_metrics, per_class_report
from .seed import set_seed


def histogram_features(path: str, bins: int = 32) -> np.ndarray:
    """Per-channel RGB histogram plus mean and std. No spatial information."""
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    feats = []
    for c in range(3):
        channel = img[:, :, c].ravel()
        hist, _ = np.histogram(channel, bins=bins, range=(0.0, 1.0), density=True)
        feats.append(hist)
        feats.append([channel.mean(), channel.std()])
    return np.concatenate([np.asarray(f, dtype=np.float32).ravel() for f in feats])


def featurise(samples: list[Sample], bins: int = 32) -> tuple[np.ndarray, np.ndarray]:
    X = np.stack([histogram_features(s.path, bins) for s in samples])
    y = np.asarray([s.label for s in samples], dtype=np.int64)
    return X, y


def run(cfg: dict) -> dict:
    set_seed(cfg.get("seed", 0))

    train_all = index_dataset(cfg["train_root"], cfg["train_dataset"])
    if cfg.get("per_class"):
        train_all = balanced_subset(train_all, cfg["per_class"], cfg.get("seed", 0))
    train_s, val_s = group_split(train_all, 0.1, cfg.get("seed", 0))

    print(f"[colour-control] featurising {len(train_s)} train patches ...")
    Xtr, ytr = featurise(train_s, cfg.get("bins", 32))

    clf = RandomForestClassifier(
        n_estimators=cfg.get("n_estimators", 300),
        n_jobs=-1,
        random_state=cfg.get("seed", 0),
        class_weight="balanced",
    )
    clf.fit(Xtr, ytr)

    report = {
        "model": "colour_only_rf",
        "trained_on": cfg["train_dataset"],
        "note": "RGB histograms only - this is the shortcut floor",
        "cohorts": {},
    }
    cohorts = {"internal_val": val_s}
    for name, spec in cfg.get("cohorts", {}).items():
        cohorts[name] = index_dataset(spec["root"], spec["dataset"])

    for name, samples in cohorts.items():
        X, y = featurise(samples, cfg.get("bins", 32))
        pred = clf.predict(X)
        m = core_metrics(y, pred)
        report["cohorts"][name] = {
            "n": int(len(y)),
            "metrics": m,
            "per_class": per_class_report(y, pred),
            "confusion": confusion(y, pred).tolist(),
        }
        print(f"[colour-control] {name:16s} acc={m['accuracy']:.4f} "
              f"macro-F1={m['macro_f1']:.4f}  <- shortcut floor")

    out = Path(cfg["out_json"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[saved] {out}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit the colour-only shortcut floor.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-json")
    args = ap.parse_args()

    from .train import load_config

    cfg = load_config(args.config)
    if args.out_json:
        cfg["out_json"] = args.out_json
    run(cfg)


if __name__ == "__main__":
    main()
