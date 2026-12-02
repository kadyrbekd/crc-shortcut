from __future__ import annotations

import argparse
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def summarise(results_dir: Path) -> str:
    """A plain-text digest of every headline number, for quick reading."""
    lines = [
        "CRC-Shortcut — results summary",
        "=" * 64,
        f"generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
    ]

    bench = results_dir / "benchmark.json"
    if bench.exists():
        with open(bench) as f:
            b = json.load(f)
        env = b.get("environment", {})
        lines += [
            "MEASURED EFFICIENCY",
            f"  device: {env.get('device_name','?')}   torch {env.get('torch','?')}",
            f"  {'model':<14}{'params M':>10}{'MACs M':>11}{'act MB':>9}{'ms/img':>9}",
        ]
        for r in b.get("models", []):
            lines.append(
                f"  {r['model']:<14}{r['params_total_M']:>10.2f}{r['macs_M']:>11.1f}"
                f"{r['peak_activation_MB']:>9.1f}"
                f"{r['inference']['ms_per_image']:>9.2f}"
            )
        lines.append("")

    runs = []
    for p in sorted(results_dir.glob("*.json")):
        if p.name in {"benchmark.json", "provenance.json"}:
            continue
        try:
            with open(p) as f:
                d = json.load(f)
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict) and "cohorts" in d:
            runs.append((p.name, d))

    if runs:
        lines += ["ACCURACY (macro-F1 by cohort)", ""]
        for name, d in runs:
            lines.append(f"  {name}   model={d.get('model','?')}  "
                         f"trained_on={d.get('trained_on','?')}")
            for cohort, res in d.get("cohorts", {}).items():
                m = res.get("metrics", {})
                tag = "  <- reference only" if cohort == "internal_val" else ""
                lines.append(
                    f"      {cohort:<16} macro-F1={m.get('macro_f1', float('nan')):.4f}"
                    f"  bal-acc={m.get('balanced_accuracy', float('nan')):.4f}"
                    f"  n={res.get('n','?')}{tag}"
                )
            for cohort, gap in (d.get("gaps") or {}).items():
                lines.append(f"      gap internal -> {cohort}: {gap:+.2f} points")
            for pert, sc in (d.get("shortcut") or {}).items():
                lines.append(
                    f"      retention under {pert}: {sc.get('retention_ratio', float('nan')):.3f}"
                    f"  (macro-F1 {sc.get('macro_f1', float('nan')):.4f})"
                )
            lines.append("")
    else:
        lines += ["ACCURACY: no evaluation runs found yet.", ""]

    cc = results_dir / "colour_control.json"
    if cc.exists():
        with open(cc) as f:
            d = json.load(f)
        lines += ["COLOUR-ONLY FLOOR (the number every model must be read against)"]
        for cohort, res in d.get("cohorts", {}).items():
            m = res.get("metrics", {})
            lines.append(
                f"      {cohort:<16} macro-F1={m.get('macro_f1', float('nan')):.4f}"
                f"  acc={m.get('accuracy', float('nan')):.4f}"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Zip results for sharing.")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    results = Path(args.results_dir)
    if not results.exists():
        print(f"{results} does not exist — nothing to bundle.")
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")
    out = Path(args.out or f"crc_results_{stamp}.zip")

    summary = summarise(results)
    (results / "SUMMARY.txt").write_text(summary)

    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in results.rglob("*"):
            if p.is_dir() or p.suffix == ".pt":
                continue
            z.write(p, p.relative_to(results.parent))
            n += 1
        # run configs and histories are small and worth keeping
        for p in Path("runs").rglob("train_result.json"):
            z.write(p, p)
            n += 1

    print(summary)
    print("=" * 64)
    print(f"[bundle] {out}  ({n} files, {out.stat().st_size / 1e6:.2f} MB)")
    print("Checkpoints (*.pt) were excluded — nothing in the analysis needs them.")


if __name__ == "__main__":
    main()
