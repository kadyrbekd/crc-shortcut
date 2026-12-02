from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from .labels import SHARED_CLASSES
from .provenance import Manifest, file_stamp, footer_text

# --- validated categorical palette (dataviz slots 1 and 2) ----------------
# Checked with validate_palette.js: CVD dE 26.6, normal-vision dE 35.2, all pass.
# Slot 2 sits just under 3:1 contrast, so every bar carries a direct value label.
SERIES = {
    "cnn": "#257de0",          # slot 1, blue      -> ResNet-18
    "transformer": "#f47230",  # slot 2, orange    -> ViT-Small
    "mamba": "#00b894",        # slot 3, aqua      -> optional third arm
    "control": "#8a8a8a",      # neutral           -> colour-only floor
}
SEQ_HUE = "#257de0"
INK = "#1f1f1f"
INK_SOFT = "#6b6b6b"
GRID = "#e4e4e4"

plt.rcParams.update({
    "font.size": 9,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK_SOFT,
    "ytick.color": INK_SOFT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})


def _family_colour(model_name: str, family_hint: str | None = None) -> str:
    if family_hint in SERIES:
        return SERIES[family_hint]
    n = model_name.lower()
    if "vit" in n or "deit" in n or "former" in n:
        return SERIES["transformer"]
    if "mamba" in n:
        return SERIES["mamba"]
    if "colour" in n or "color" in n or "rf" in n:
        return SERIES["control"]
    return SERIES["cnn"]


def _stamp(fig, stamps, device=None):
    fig.text(0.005, 0.004, footer_text(stamps, device), fontsize=4.6,
             color="#9a9a9a", ha="left", va="bottom")


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[fig] {path}")


# =========================================================== efficiency
def efficiency_small_multiples(bench: dict, stamp: dict, out: Path, man: Manifest):
    rows = bench["models"]
    names = [r["model"] for r in rows]
    cols = [_family_colour(r["model"], r.get("family")) for r in rows]

    panels = [
        ("Parameters", [r["params_total_M"] for r in rows], "M", "{:.2f}"),
        ("Forward MACs", [r["macs_M"] for r in rows], "M", "{:,.0f}"),
        ("Peak activation", [r["peak_activation_MB"] for r in rows], "MB", "{:.1f}"),
        ("Inference latency", [r["inference"]["ms_per_image"] for r in rows],
         "ms / image", "{:.1f}"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(9.4, 2.5))
    for ax, (title, vals, unit, fmt) in zip(axes, panels):
        bars = ax.bar(names, vals, color=cols, width=0.56, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v),
                    ha="center", va="bottom", fontsize=8.5, color=INK,
                    fontweight="bold")
        ax.set_title(title, fontsize=9.5, color=INK, pad=7)
        ax.set_ylabel(unit, fontsize=8, color=INK_SOFT)
        ax.set_ylim(0, max(vals) * 1.26)
        ax.tick_params(axis="x", labelsize=8.5)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        _grid(ax)

    dev = bench.get("environment", {}).get("device_name", bench.get("device"))
    fig.suptitle(
        "Measured cost of each architecture  —  first three panels are hardware-independent",
        fontsize=10.5, y=1.07, color=INK, fontweight="bold",
    )
    fig.tight_layout()
    _stamp(fig, [stamp], device=dev)
    p = out / "efficiency_small_multiples.png"
    _save(fig, p)
    man.add(str(p), [stamp],
            "Parameters, forward MACs, peak activation memory and inference latency "
            "for each model, measured by `src.benchmark`. One panel per metric "
            "because the scales differ by orders of magnitude.",
            device=dev,
            notes="Parameters, MACs and activation memory are identical on any "
                  "machine; only the latency panel depends on the device named above.")


def efficiency_ratio(bench: dict, stamp: dict, out: Path, man: Manifest):
    rows = bench["models"]
    if len(rows) < 2:
        print("[skip] efficiency_ratio — needs two models")
        return
    base, targ = rows[0], rows[1]

    metrics = [
        ("Parameters", targ["params_total_M"] / base["params_total_M"]),
        ("Forward MACs", targ["macs_M"] / base["macs_M"]),
        ("Peak activation", targ["peak_activation_MB"] / base["peak_activation_MB"]),
        ("Inference latency",
         targ["inference"]["ms_per_image"] / base["inference"]["ms_per_image"]),
    ]
    labels = [m[0] for m in metrics]
    vals = [m[1] for m in metrics]

    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    bars = ax.barh(labels, vals, color=SERIES["transformer"], height=0.56, zorder=3)
    ax.axvline(1.0, color=SERIES["cnn"], linewidth=1.6, zorder=4)
    ax.text(1.0, len(labels) - 0.38, f"  {base['model']} = 1.0",
            color=SERIES["cnn"], fontsize=8.5, fontweight="bold", va="center")
    for b, v in zip(bars, vals):
        ax.text(v + max(vals) * 0.02, b.get_y() + b.get_height() / 2,
                f"{v:.2f}×", va="center", fontsize=9, color=INK, fontweight="bold")
    ax.set_xlim(0, max(vals) * 1.22)
    ax.set_xlabel(f"cost of {targ['model']} relative to {base['model']}",
                  fontsize=8.5, color=INK_SOFT)
    ax.invert_yaxis()
    _grid(ax, axis="x")
    ax.set_title(f"{targ['model']} versus {base['model']}: measured cost ratio",
                 fontsize=10.5, color=INK, fontweight="bold", pad=8)
    fig.tight_layout()
    dev = bench.get("environment", {}).get("device_name", bench.get("device"))
    _stamp(fig, [stamp], device=dev)
    p = out / "efficiency_ratio.png"
    _save(fig, p)
    man.add(str(p), [stamp],
            f"Cost of {targ['model']} relative to {base['model']} on four measured "
            f"metrics. Values are the quotient of the measurements in "
            f"`benchmark.json`; nothing is quoted from the literature.",
            device=dev)


# =========================================================== accuracy
def _load_runs(results_dir: Path) -> list[tuple[dict, dict]]:
    runs = []
    for p in sorted(results_dir.glob("*.json")):
        if p.name in {"benchmark.json", "provenance.json"}:
            continue
        if "colour_control" in p.name or "color_control" in p.name:
            continue  # the control is drawn by colour_floor(), not as a model run
        try:
            with open(p) as f:
                d = json.load(f)
        except json.JSONDecodeError:
            continue
        if not (isinstance(d, dict) and "cohorts" in d):
            continue
        if str(d.get("model", "")).startswith("colour_only"):
            continue  # ditto, by content as well as by filename
        runs.append((d, file_stamp(p)))
    return runs


def _group_by_model(runs):
    groups = {}
    for report, st in runs:
        key = (report.get("model", "?"), report.get("trained_on", "?"))
        groups.setdefault(key, []).append((report, st))
    return groups


def macro_f1_by_cohort(runs, out: Path, man: Manifest):
    if not runs:
        print("[skip] macro_f1 — no evaluation JSONs in results/")
        return
    cohort_names = []
    for report, _ in runs:
        for c in report["cohorts"]:
            if c not in cohort_names:
                cohort_names.append(c)

    # One series per model, averaged over seeds, with the spread as error bars.
    series = []
    for (model, trained), members in _group_by_model(runs).items():
        vals, errs = [], []
        for c in cohort_names:
            xs = [m[0]["cohorts"].get(c, {}).get("metrics", {}).get("macro_f1")
                  for m in members]
            xs = [x for x in xs if x is not None]
            vals.append(float(np.mean(xs)) if xs else None)
            errs.append(float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0)
        label = model if len(members) == 1 else f"{model}  (n={len(members)} seeds)"
        series.append({
            "label": label, "model": model, "vals": vals, "errs": errs,
            "stamp": [m[1] for m in members],
        })

    x = np.arange(len(cohort_names))
    n = len(series)
    width = min(0.72 / n, 0.3)

    fig, ax = plt.subplots(figsize=(7.4, 3.45))
    for i, s in enumerate(series):
        off = (i - (n - 1) / 2) * width
        vals = [v if v is not None else 0 for v in s["vals"]]
        bars = ax.bar(x + off, vals, width * 0.92,
                      color=_family_colour(s["model"]), label=s["label"], zorder=3,
                      yerr=s.get("errs"), capsize=3,
                      error_kw={"ecolor": "#444444", "lw": 1.0, "zorder": 5})
        for b, v, e in zip(bars, s["vals"], s.get("errs", [0] * len(bars))):
            if v is None:
                continue
            ax.text(b.get_x() + b.get_width() / 2, v + e, f"{v:.3f}", ha="center",
                    va="bottom", fontsize=7.4, color=INK, fontweight="bold")
    ax.set_xticks(x, [c.replace("_", " ") for c in cohort_names], fontsize=9)
    ax.set_ylabel("macro-F1", fontsize=9, color=INK)
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=8, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.12), ncols=min(len(series), 3))
    _grid(ax)
    ax.set_title("Macro-F1 by cohort  —  the external and cross-dataset bars are the result",
                 fontsize=10.5, color=INK, fontweight="bold", pad=8)
    fig.tight_layout()
    stamps = [st for s in series for st in s["stamp"]]
    _stamp(fig, stamps[:3])
    p = out / "macro_f1_by_cohort.png"
    _save(fig, p)
    man.add(str(p), stamps,
            "Macro-F1 for each model on every evaluated cohort, read from the "
            "`cohorts.*.metrics.macro_f1` field of each evaluation JSON. Bars are "
            "the mean over seeds; error bars are the sample standard deviation.",
            notes="Internal validation is shown for comparison only — it is "
                  "leakage-inflated by construction and is not the result.")


def generalisation_gap(runs, out: Path, man: Manifest):
    rows = [(rep, st) for rep, st in runs if rep.get("gaps")]
    if not rows:
        print("[skip] gap — no run has a `gaps` block yet")
        return
    labels, vals, cols, stamps = [], [], [], []
    for rep, st in rows:
        for cohort, gap in rep["gaps"].items():
            labels.append(f"{rep.get('model','?')}\n→ {cohort.replace('_',' ')}")
            vals.append(gap)
            cols.append(_family_colour(rep.get("model", "?")))
        stamps.append(st)

    fig, ax = plt.subplots(figsize=(6.8, 2.9))
    bars = ax.bar(labels, vals, color=cols, width=0.55, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:+.2f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=8.5, color=INK,
                fontweight="bold")
    ax.axhline(0, color=INK_SOFT, linewidth=1.0)
    ax.set_ylabel("percentage points lost", fontsize=9, color=INK)
    _grid(ax)
    ax.set_title("Generalisation gap: internal validation minus held-out cohort",
                 fontsize=10.5, color=INK, fontweight="bold", pad=8)
    fig.tight_layout()
    _stamp(fig, stamps)
    p = out / "generalisation_gap.png"
    _save(fig, p)
    man.add(str(p), stamps,
            "Internal-validation macro-F1 minus held-out-cohort macro-F1, in "
            "percentage points, from the `gaps` field of each evaluation JSON.")


def retention(runs, out: Path, man: Manifest):
    rows = [(r, st) for r, st in runs if r.get("shortcut")]
    if not rows:
        print("[skip] retention — no run has a `shortcut` block yet")
        return
    perts = []
    for r, _ in rows:
        for k in r["shortcut"]:
            if k not in perts:
                perts.append(k)

    groups = _group_by_model(rows)
    x = np.arange(len(perts))
    n = len(groups)
    width = min(0.7 / n, 0.3)

    fig, ax = plt.subplots(figsize=(6.6, 3.35))
    stamps = []
    for i, ((model, _trained), members) in enumerate(groups.items()):
        stamps.extend(m[1] for m in members)
        off = (i - (n - 1) / 2) * width
        means, errs = [], []
        for k in perts:
            xs = [m[0]["shortcut"].get(k, {}).get("retention_ratio") for m in members]
            xs = [v for v in xs if v is not None]
            means.append(float(np.mean(xs)) if xs else 0.0)
            errs.append(float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0)
        label = model if len(members) == 1 else f"{model}  (n={len(members)} seeds)"
        bars = ax.bar(x + off, means, width * 0.92, color=_family_colour(model),
                      label=label, zorder=3, yerr=errs, capsize=3,
                      error_kw={"ecolor": "#444444", "lw": 1.0, "zorder": 5})
        for b, v, e in zip(bars, means, errs):
            ax.text(b.get_x() + b.get_width() / 2, v + e, f"{v:.3f}", ha="center",
                    va="bottom", fontsize=7.8, color=INK, fontweight="bold")

    ax.axhline(1.0, color=INK_SOFT, linewidth=1.2, linestyle="--", zorder=4)
    ax.text(-0.46, 1.012, "no loss", fontsize=7.2, color=INK_SOFT, ha="left")
    ax.set_xticks(x, [p.replace("_", " ") for p in perts], fontsize=9)
    ax.set_ylabel("fraction of macro-F1 retained", fontsize=9, color=INK)
    ax.set_ylim(0, 1.18)
    ax.legend(fontsize=8.5, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.11), ncols=min(n, 3))
    _grid(ax)
    ax.set_title("Shortcut retention: how much survives when colour is removed",
                 fontsize=10.5, color=INK, fontweight="bold", pad=8)
    fig.tight_layout()
    _stamp(fig, stamps[:3])
    p_out = out / "retention.png"
    _save(fig, p_out)
    man.add(str(p_out), stamps,
            "Perturbed macro-F1 divided by clean macro-F1 on the same cohort, from "
            "the `shortcut.*.retention_ratio` field. Bars are the mean over seeds, "
            "error bars the sample standard deviation. A low bar means the model "
            "was relying on colour rather than morphology.")


def confusion_matrices(runs, out: Path, man: Manifest):
    drawn = 0
    for rep, st in runs:
        for cohort, res in rep.get("cohorts", {}).items():
            if "confusion" not in res:
                continue
            cm = np.asarray(res["confusion"], dtype=float)
            if cm.size == 0:
                continue
            norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

            fig, ax = plt.subplots(figsize=(4.4, 3.9))
            im = ax.imshow(norm, cmap=_seq_cmap(), vmin=0, vmax=1)
            ax.set_xticks(range(len(SHARED_CLASSES)), SHARED_CLASSES,
                          rotation=45, ha="right", fontsize=8)
            ax.set_yticks(range(len(SHARED_CLASSES)), SHARED_CLASSES, fontsize=8)
            ax.set_xlabel("predicted", fontsize=9)
            ax.set_ylabel("true", fontsize=9)
            for i in range(norm.shape[0]):
                for j in range(norm.shape[1]):
                    if norm[i, j] >= 0.005:
                        ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                                fontsize=6.4,
                                color="white" if norm[i, j] > 0.55 else INK)
            ax.set_title(f"{Path(st['name']).stem} · {cohort.replace('_',' ')}",
                         fontsize=10, color=INK, fontweight="bold", pad=8)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.ax.tick_params(labelsize=7)
            cb.outline.set_visible(False)
            fig.tight_layout()
            _stamp(fig, [st])
            run_id = Path(st["name"]).stem  # unique per model AND seed
            p = out / f"confusion_{run_id}_{cohort}.png"
            _save(fig, p)
            man.add(str(p), [st],
                    f"Row-normalised confusion matrix for {rep.get('model','?')} on "
                    f"cohort `{cohort}`, from the `confusion` field. Rows are the "
                    f"true class, columns the prediction.")
            drawn += 1
    if not drawn:
        print("[skip] confusion — no evaluation JSON has a `confusion` block yet")


def _seq_cmap():
    """Single-hue sequential ramp, light to dark — never a rainbow."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "crc_blue", ["#ffffff", "#cfe2f8", "#8ebdf0", "#4f95e6", SEQ_HUE, "#16407a"]
    )


def colour_floor(results_dir: Path, runs, out: Path, man: Manifest):
    """The colour-only control against the deep models — the key comparison."""
    cc = results_dir / "colour_control.json"
    if not cc.exists():
        print("[skip] colour_floor — results/colour_control.json not found")
        return
    st_cc = file_stamp(cc)
    with open(cc) as f:
        control = json.load(f)

    cohorts = list(control.get("cohorts", {}))
    if not cohorts:
        print("[skip] colour_floor — control has no cohorts")
        return

    entries = [{
        "label": "colour histogram only",
        "colour": SERIES["control"],
        "means": [control["cohorts"][c]["metrics"]["macro_f1"] for c in cohorts],
        "errs": [0.0] * len(cohorts),
        "stamps": [st_cc],
    }]
    # One bar per MODEL, averaged over seeds — not one bar per run.
    for (model, _trained), members in _group_by_model(runs).items():
        means, errs = [], []
        for c in cohorts:
            xs = [m[0]["cohorts"].get(c, {}).get("metrics", {}).get("macro_f1")
                  for m in members]
            xs = [v for v in xs if v is not None]
            means.append(float(np.mean(xs)) if xs else 0.0)
            errs.append(float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0)
        if not any(means):
            continue
        entries.append({
            "label": model if len(members) == 1 else f"{model}  (n={len(members)})",
            "colour": _family_colour(model),
            "means": means, "errs": errs,
            "stamps": [m[1] for m in members],
        })

    x = np.arange(len(cohorts))
    n = len(entries)
    width = min(0.74 / n, 0.26)

    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    stamps = []
    for i, e in enumerate(entries):
        stamps.extend(e["stamps"])
        off = (i - (n - 1) / 2) * width
        bars = ax.bar(x + off, e["means"], width * 0.9, color=e["colour"],
                      label=e["label"], zorder=3, yerr=e["errs"], capsize=3,
                      error_kw={"ecolor": "#444444", "lw": 1.0, "zorder": 5})
        for bar, v, er in zip(bars, e["means"], e["errs"]):
            ax.text(bar.get_x() + bar.get_width() / 2, v + er, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=7.6, color=INK,
                    fontweight="bold")
    ax.set_xticks(x, [c.replace("_", " ") for c in cohorts], fontsize=9.5)
    ax.set_ylabel("macro-F1", fontsize=9, color=INK)
    ax.set_ylim(0, 1.13)
    ax.legend(fontsize=8.5, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.11), ncols=min(n, 3))
    _grid(ax)
    ax.set_title("Against the shortcut floor: what colour alone already achieves",
                 fontsize=10.5, color=INK, fontweight="bold", pad=8)
    fig.tight_layout()

    seen, uniq = set(), []
    for stm in stamps:
        if stm["sha256"] not in seen:
            seen.add(stm["sha256"])
            uniq.append(stm)
    _stamp(fig, uniq[:3])
    p_out = out / "colour_floor.png"
    _save(fig, p_out)
    man.add(str(p_out), uniq,
            "Macro-F1 of a random forest fitted on RGB histograms alone, beside each "
            "deep model, on the same cohorts. Deep bars are the mean over seeds with "
            "the sample standard deviation as error bars. The grey bar is the floor "
            "every other bar has to be read against.")


def training_curves(runs_dir: Path, out: Path, man: Manifest):
    files = sorted(runs_dir.glob("*/train_result.json"))
    if not files:
        print("[skip] training_curve — no runs/*/train_result.json yet")
        return

    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    stamps, any_series = [], False
    for fp in files:
        with open(fp) as f:
            d = json.load(f)
        hist = d.get("history", [])
        if not hist:
            continue
        model = d.get("config", {}).get("model", fp.parent.name)
        epochs = [h["epoch"] + 1 for h in hist]
        vals = [h["val"]["macro_f1"] for h in hist]
        ax.plot(epochs, vals, linewidth=2.0, marker="o", markersize=4,
                color=_family_colour(model), label=f"{model} · {fp.parent.name}",
                zorder=3)
        stamps.append(file_stamp(fp))
        any_series = True

    if not any_series:
        plt.close(fig)
        print("[skip] training_curve — histories are empty")
        return

    ax.set_xlabel("epoch", fontsize=9)
    ax.set_ylabel("validation macro-F1", fontsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    _grid(ax)
    ax.set_title("Validation macro-F1 per epoch", fontsize=10.5, color=INK,
                 fontweight="bold", pad=8)
    fig.tight_layout()
    _stamp(fig, stamps)
    p = out / "training_curve.png"
    _save(fig, p)
    man.add(str(p), stamps,
            "Validation macro-F1 at each epoch, from the `history` field of every "
            "`train_result.json`. Early stopping means curves can differ in length.")


# =========================================================== driver
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Draw every report figure from run outputs only."
    )
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out-dir", default="results/figures")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    man = Manifest()

    bench_path = results_dir / "benchmark.json"
    if bench_path.exists():
        st = file_stamp(bench_path)
        with open(bench_path) as f:
            bench = json.load(f)
        efficiency_small_multiples(bench, st, out, man)
        efficiency_ratio(bench, st, out, man)
    else:
        print(f"[skip] efficiency — {bench_path} not found "
              f"(run `python -m src.benchmark`)")

    runs = _load_runs(results_dir)
    macro_f1_by_cohort(runs, out, man)
    generalisation_gap(runs, out, man)
    retention(runs, out, man)
    confusion_matrices(runs, out, man)
    colour_floor(results_dir, runs, out, man)
    training_curves(Path(args.runs_dir), out, man)

    if man.records:
        js, md = man.write(out)
        print(f"\n[provenance] {md}")
        print(f"[provenance] {js}")
        print(f"[provenance] {len(man.records)} figure(s) recorded. "
              f"Audit with: python -m src.provenance --verify")
    else:
        print("\nNo figures drawn — no run outputs found. Nothing was invented.")


if __name__ == "__main__":
    main()
