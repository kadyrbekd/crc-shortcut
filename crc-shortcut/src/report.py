"""Collate run JSONs into the tables and figures that go in the report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .labels import SHARED_CLASSES


def load_runs(results_dir: str | Path) -> list[dict]:
    runs = []
    for p in sorted(Path(results_dir).rglob("*.json")):
        try:
            with open(p) as f:
                d = json.load(f)
            if "cohorts" in d:
                d["_file"] = str(p)
                runs.append(d)
        except (json.JSONDecodeError, OSError):
            continue
    return runs


def main_table(runs: list[dict]) -> str:
    """Model x cohort macro-F1, with the gap and the retention ratios."""
    head = (
        f"{'model':<14}{'trained_on':<12}{'cohort':<16}"
        f"{'macro_F1':>10}{'bal_acc':>10}{'gap_pts':>10}"
    )
    lines = [head, "-" * len(head)]
    for r in runs:
        model = str(r.get("model", "?"))[:13]
        trained = str(r.get("trained_on", "?"))[:11]
        gaps = r.get("gaps", {})
        for cohort, res in r.get("cohorts", {}).items():
            m = res["metrics"]
            gap = gaps.get(cohort)
            gap_s = f"{gap:+.2f}" if isinstance(gap, (int, float)) else "-"
            lines.append(
                f"{model:<14}{trained:<12}{cohort:<16}"
                f"{m['macro_f1']:>10.4f}{m['balanced_accuracy']:>10.4f}{gap_s:>10}"
            )
    return "\n".join(lines)


def shortcut_table(runs: list[dict]) -> str:
    head = f"{'model':<14}{'perturbation':<14}{'macro_F1':>10}{'retention':>11}"
    lines = [head, "-" * len(head)]
    for r in runs:
        for pert, d in r.get("shortcut", {}).items():
            lines.append(
                f"{str(r.get('model','?'))[:13]:<14}{pert:<14}"
                f"{d['macro_f1']:>10.4f}{d['retention_ratio']:>11.3f}"
            )
    return "\n".join(lines)


def efficiency_table(runs: list[dict]) -> str:
    head = (
        f"{'model':<14}{'params_M':>10}{'MACs_M':>10}"
        f"{'ms/img':>9}{'img/s':>9}  device"
    )
    lines = [head, "-" * len(head)]
    for r in runs:
        e = r.get("efficiency")
        if not e:
            continue
        macs = e.get("macs_millions")
        lines.append(
            f"{str(r.get('model','?'))[:13]:<14}"
            f"{e['params_total'] / 1e6:>10.2f}"
            f"{(macs if macs else float('nan')):>10.1f}"
            f"{e.get('ms_per_image', float('nan')):>9.2f}"
            f"{e.get('images_per_sec', float('nan')):>9.1f}  {e.get('device','?')}"
        )
    return "\n".join(lines)


def plot_confusion(run: dict, cohort: str, out_png: str | Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(run["cohorts"][cohort]["confusion"], dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(5.4, 4.8), dpi=160)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(SHARED_CLASSES)), SHARED_CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(SHARED_CLASSES)), SHARED_CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{run.get('model','?')} - {cohort} (row-normalised)")
    for i in range(len(SHARED_CLASSES)):
        for j in range(len(SHARED_CLASSES)):
            if norm[i, j] > 0.01:
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                        fontsize=7, color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[fig] {out_png}")


def plot_retention(runs: list[dict], out_png: str | Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models, gray, stain = [], [], []
    for r in runs:
        sc = r.get("shortcut", {})
        if not sc:
            continue
        models.append(r.get("model", "?"))
        gray.append(sc.get("grayscale", {}).get("retention_ratio", np.nan))
        stain.append(sc.get("stain", {}).get("retention_ratio", np.nan))
    if not models:
        return

    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=160)
    ax.bar(x - 0.2, gray, 0.38, label="grayscale")
    ax.bar(x + 0.2, stain, 0.38, label="stain shift")
    ax.axhline(1.0, color="#555", lw=0.8, ls="--")
    ax.set_xticks(x, models)
    ax.set_ylabel("retention ratio")
    ax.set_title("How much accuracy survives when colour is removed")
    ax.legend()
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[fig] {out_png}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build report tables and figures.")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out-dir", default="results/report")
    args = ap.parse_args()

    runs = load_runs(args.results_dir)
    if not runs:
        print(f"No result JSONs under {args.results_dir}. Run training first.")
        return

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    blocks = [
        ("Main results (macro-F1 by cohort)", main_table(runs)),
        ("Shortcut ablations", shortcut_table(runs)),
        ("Efficiency", efficiency_table(runs)),
    ]
    text = "\n\n".join(f"### {t}\n{b}" for t, b in blocks)
    (out / "tables.txt").write_text(text + "\n")
    print(text)
    print(f"\n[saved] {out / 'tables.txt'}")

    for r in runs:
        for cohort in r.get("cohorts", {}):
            tag = f"{r.get('model','m')}_{r.get('trained_on','d')}_{cohort}"
            plot_confusion(r, cohort, out / f"confusion_{tag}.png")
    plot_retention(runs, out / "retention.png")


if __name__ == "__main__":
    main()
