"""Provenance: make every number traceable to the file that produced it.

The problem this solves: a reviewer looking at a figure has no way to tell
whether the number in it came from a real run or was typed in by hand. So every
figure this project ships carries, printed on the image itself:

    source JSON filename · sha256[:12] · UTC timestamp · device (for timings)

and `results/PROVENANCE.md` lists every figure against its sources with the same
hashes. Re-run `python -m src.provenance --verify` and it re-hashes every source
and reports any figure whose inputs have changed since it was drawn.

The rule the whole thing rests on: **the figure code contains no numbers.** It
reads a JSON produced by a run, or it refuses to draw. There is no code path
that invents a value.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def file_stamp(path: str | Path) -> dict:
    """Identity of one source file, at the moment it was read."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} does not exist. Figures are drawn from run outputs only — "
            f"run the pipeline first; nothing is plotted from hardcoded values."
        )
    st = p.stat()
    return {
        "name": p.name,
        "path": str(p),
        "sha256": sha256_file(p),
        "bytes": st.st_size,
        "modified_utc": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(
            timespec="seconds"
        ),
    }


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def footer_text(stamps: list[dict], device: str | None = None) -> str:
    """The one-line attribution printed on every figure."""
    parts = [f"{s['name']} · sha256 {s['sha256'][:12]}" for s in stamps]
    line = "source: " + "   |   ".join(parts)
    line += f"   |   drawn {now_utc()}"
    if device:
        line += f"   |   timings measured on {device}"
    return line


class Manifest:
    """Accumulates one record per figure, then writes the audit trail."""

    def __init__(self) -> None:
        self.records: list[dict] = []

    def add(self, figure: str, sources: list[dict], description: str,
            device: str | None = None, notes: str | None = None) -> None:
        self.records.append({
            "figure": Path(figure).name,
            "description": description,
            "sources": sources,
            "device": device,
            "notes": notes,
            "drawn_utc": now_utc(),
        })

    def write(self, out_dir: str | Path) -> tuple[Path, Path]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        js = out_dir / "provenance.json"
        md = out_dir / "PROVENANCE.md"

        with open(js, "w") as f:
            json.dump({"generated_utc": now_utc(), "figures": self.records}, f, indent=2)

        lines = [
            "# Provenance of every figure and number",
            "",
            "Every figure below was drawn by `src/figures.py` directly from the listed",
            "JSON file(s). The figure code contains no numeric literals: if a source is",
            "missing the figure is skipped rather than drawn from assumed values.",
            "",
            "Verify with:",
            "",
            "```bash",
            "python -m src.provenance --verify",
            "```",
            "",
            "It re-hashes every source and flags any figure whose inputs changed since",
            "it was drawn.",
            "",
        ]
        for r in self.records:
            lines.append(f"## `{r['figure']}`")
            lines.append("")
            lines.append(r["description"])
            lines.append("")
            if r.get("device"):
                lines.append(f"- **Timings measured on:** {r['device']}")
            if r.get("notes"):
                lines.append(f"- **Note:** {r['notes']}")
            lines.append(f"- **Drawn (UTC):** {r['drawn_utc']}")
            lines.append("- **Sources:**")
            for s in r["sources"]:
                lines.append(
                    f"  - `{s['name']}` — sha256 `{s['sha256']}` "
                    f"({s['bytes']:,} bytes, modified {s['modified_utc']})"
                )
            lines.append("")
        md.write_text("\n".join(lines))
        return js, md


def verify(out_dir: str | Path) -> int:
    """Re-hash every recorded source; return the number of problems found."""
    js = Path(out_dir) / "provenance.json"
    if not js.exists():
        print(f"No manifest at {js}. Run `python -m src.figures` first.")
        return 1

    with open(js) as f:
        manifest = json.load(f)

    problems = 0
    for rec in manifest["figures"]:
        for s in rec["sources"]:
            p = Path(s["path"])
            if not p.exists():
                print(f"MISSING  {rec['figure']:<34} source gone: {s['name']}")
                problems += 1
                continue
            current = sha256_file(p)
            if current != s["sha256"]:
                print(f"CHANGED  {rec['figure']:<34} {s['name']}")
                print(f"         recorded {s['sha256'][:16]}  now {current[:16]}")
                problems += 1
            else:
                print(f"ok       {rec['figure']:<34} {s['name']} "
                      f"({current[:12]})")

    print()
    if problems:
        print(f"{problems} problem(s): a figure no longer matches its source. "
              f"Re-run `python -m src.figures`.")
    else:
        print(f"All {len(manifest['figures'])} figure(s) match their recorded sources.")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description="Figure provenance audit trail.")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--dir", default="results/figures")
    args = ap.parse_args()
    if args.verify:
        raise SystemExit(1 if verify(args.dir) else 0)
    print("Nothing to do. Use --verify, or run `python -m src.figures` to draw.")


if __name__ == "__main__":
    main()
