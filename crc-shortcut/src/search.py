"""Budget-matched hyper-parameter search.

Both models get the *same* number of trials over the *same* search space. That
parity is the point: without it, a win could just mean one model was tuned harder.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import optuna

from .train import load_config, train_model


def suggest(trial: optuna.Trial, base: dict) -> dict:
    cfg = copy.deepcopy(base)
    cfg["lr"] = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
    cfg["weight_decay"] = trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True)
    cfg["augment"] = trial.suggest_categorical("augment", ["light", "medium", "heavy"])
    cfg["freeze"] = trial.suggest_categorical("freeze", ["head", "last_block", "full"])
    cfg["label_smoothing"] = trial.suggest_categorical("label_smoothing", [0.0, 0.1])
    cfg["out_dir"] = f"{base['out_dir']}/trial_{trial.number:03d}"
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description="Optuna TPE search (budget-matched).")
    ap.add_argument("--config", required=True)
    ap.add_argument("--trials", type=int, default=15,
                    help="Keep identical across models.")
    ap.add_argument("--epochs", type=int, default=8,
                    help="Shorter than the final run; the winner is retrained in full.")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    base = load_config(args.config)
    base["epochs"] = args.epochs
    base["out_dir"] = str(Path(base["out_dir"]).parent / f"search_{base['model']}")

    sampler = optuna.samplers.TPESampler(seed=base.get("seed", 0))
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        cfg = suggest(trial, base)
        return train_model(cfg)["best_val_macro_f1"]

    study.optimize(objective, n_trials=args.trials)

    out = Path(args.out_json or f"results/search_{base['model']}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(
            {
                "model": base["model"],
                "n_trials": args.trials,
                "best_value": study.best_value,
                "best_params": study.best_params,
                "trials": [
                    {"number": t.number, "value": t.value, "params": t.params}
                    for t in study.trials
                ],
            },
            f,
            indent=2,
        )
    print(f"\nBest val macro-F1 {study.best_value:.4f}")
    print(f"Best params: {study.best_params}")
    print(f"[saved] {out}  -> copy these into the model's config and retrain in full")


if __name__ == "__main__":
    main()
