"""Resumable Stage 2 driver.

Colab recycles a runtime after a few hours, and a plain loop over
train -> evaluate loses everything when it does. This driver makes the run
*idempotent*: every unit of work checks whether its output already exists and
skips it if so, so a disconnect costs one model-seed rather than the whole run.

Two rules make that work:

1. **Outputs go to Drive, not local disk.** Pass ``--out-root`` pointing inside
   your mounted Drive. Local disk is wiped on restart; Drive is not.
2. **Each model-seed is one unit.** Training writes a checkpoint, evaluation
   writes a result JSON. Re-running skips any unit whose JSON exists, and skips
   just the training half if the checkpoint exists but the JSON does not.

    python -m src.stage2 --out-root /content/drive/MyDrive/crc-stage2
    python -m src.stage2 --out-root ... --dry-run     # show the plan only

Re-run the same command after any disconnect. It picks up where it stopped.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

from .train import load_config, train_model


def unit_paths(out_root: Path, model: str, seed: int,
               tag: str = "nct") -> tuple[Path, Path]:
    """Where one unit's checkpoint and result live.

    ``tag`` names the training direction, so the forward run (train on cohort A)
    and the reverse run (train on cohort B) never collide in the same out-root.
    """
    run_dir = out_root / "runs" / f"{model}_{tag}_seed{seed}"
    result = out_root / "results" / f"{model}_{tag}_seed{seed}.json"
    return run_dir, result


def plan(out_root: Path, models: list[str], seeds: list[int],
         tag: str = "nct") -> list[dict]:
    rows = []
    for model in models:
        for seed in seeds:
            run_dir, result = unit_paths(out_root, model, seed, tag)
            ckpt = run_dir / "best.pt"
            if result.exists():
                state = "done"
            elif ckpt.exists():
                state = "evaluate only"
            else:
                state = "train + evaluate"
            rows.append({
                "model": model, "seed": seed, "state": state,
                "run_dir": run_dir, "result": result, "ckpt": ckpt,
            })
    return rows


def print_plan(rows: list[dict]) -> None:
    print(f"{'model':<13}{'seed':>5}   {'work'}")
    print("-" * 48)
    for r in rows:
        mark = "  ok  " if r["state"] == "done" else "      "
        print(f"{r['model']:<13}{r['seed']:>5} {mark} {r['state']}")
    todo = [r for r in rows if r["state"] != "done"]
    print(f"\n{len(rows) - len(todo)} of {len(rows)} units already complete; "
          f"{len(todo)} to run.")


def run_unit(row: dict, base_cfg: dict, out_root: Path, eval_cfg_path: str) -> None:
    model, seed = row["model"], row["seed"]
    print(f"\n{'=' * 64}\n=== {model} seed {seed} — {row['state']}\n{'=' * 64}")
    t0 = time.time()

    if row["state"] == "train + evaluate":
        cfg = copy.deepcopy(base_cfg)
        cfg["model"] = model
        cfg["seed"] = seed
        cfg["out_dir"] = str(row["run_dir"])
        train_model(cfg)
        print(f"[train] {(time.time() - t0) / 60:.1f} min")

    # ---- evaluate -------------------------------------------------------
    from .evaluate import run_evaluation

    ecfg = load_config(eval_cfg_path)
    ecfg["model"] = model
    ecfg["checkpoint"] = str(row["ckpt"])
    ecfg["out_json"] = str(row["result"])
    row["result"].parent.mkdir(parents=True, exist_ok=True)
    run_evaluation(ecfg)
    print(f"[unit ] total {(time.time() - t0) / 60:.1f} min")


def main() -> None:
    ap = argparse.ArgumentParser(description="Resumable Stage 2 runner.")
    ap.add_argument("--out-root", required=True,
                    help="Directory for runs/ and results/. Put this in Drive.")
    ap.add_argument("--train-config", default="configs/stage2_base.yaml")
    ap.add_argument("--eval-config", default=None,
                    help="Defaults to --train-config.")
    ap.add_argument("--models", nargs="*", default=["resnet18", "vit_small"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--tag", default="nct",
                    help="Names the training direction in output filenames. Use a "
                         "different tag for the reverse run (e.g. crc5000) so the "
                         "two directions coexist in one out-root.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-units", type=int, default=None,
                    help="Stop after this many units — useful for short sessions.")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "runs").mkdir(exist_ok=True)
    (out_root / "results").mkdir(exist_ok=True)

    base_cfg = load_config(args.train_config)
    eval_cfg_path = args.eval_config or args.train_config

    rows = plan(out_root, args.models, args.seeds, args.tag)
    print_plan(rows)

    if args.dry_run:
        print("\n--dry-run: nothing executed.")
        return

    todo = [r for r in rows if r["state"] != "done"]
    if args.max_units:
        todo = todo[: args.max_units]
        print(f"\nRunning {len(todo)} unit(s) this session (--max-units).")

    for r in todo:
        try:
            run_unit(r, base_cfg, out_root, eval_cfg_path)
        except KeyboardInterrupt:
            print("\n[interrupted] progress so far is saved; re-run to resume.")
            raise
        except Exception as exc:  # noqa: BLE001
            print(f"[FAILED] {r['model']} seed {r['seed']}: "
                  f"{type(exc).__name__}: {exc}")
            print("Continuing with the next unit; re-run later to retry this one.")

    print(f"\n{'=' * 64}")
    print_plan(plan(out_root, args.models, args.seeds, args.tag))
    print(f"\nResults in {out_root / 'results'}")
    print("When every unit says ok, run:  python -m src.figures "
          f"--results-dir {out_root / 'results'} --runs-dir {out_root / 'runs'}")


if __name__ == "__main__":
    main()
