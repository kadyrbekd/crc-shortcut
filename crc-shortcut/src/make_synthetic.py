from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .labels import SHARED_CLASSES

# Deliberate per-class colour bias, so the shortcut is present and measurable.
CLASS_TINT = {
    "ADI": (0.95, 0.90, 0.92),
    "BACK": (0.98, 0.98, 0.98),
    "DEB": (0.70, 0.62, 0.68),
    "LYM": (0.55, 0.50, 0.75),
    "NORM": (0.80, 0.65, 0.80),
    "STR": (0.85, 0.70, 0.78),
    "TUM": (0.65, 0.45, 0.70),
}


def make_patch(cls: str, size: int, rng: np.random.Generator,
               stain_shift: np.ndarray) -> Image.Image:
    """Texture (frequency varies by class) modulated by a class colour tint."""
    idx = SHARED_CLASSES.index(cls)
    freq = 2.0 + 2.5 * idx  # each class gets its own spatial frequency
    xs = np.linspace(0, 2 * np.pi, size)
    gx, gy = np.meshgrid(xs, xs)
    phase = rng.uniform(0, 2 * np.pi)
    texture = 0.5 + 0.25 * np.sin(freq * gx + phase) * np.cos(freq * gy + phase)
    texture += rng.normal(0, 0.06, texture.shape)
    texture = np.clip(texture, 0, 1)

    tint = np.asarray(CLASS_TINT[cls], dtype=np.float32) * stain_shift
    rgb = np.clip(texture[..., None] * tint[None, None, :], 0, 1)
    return Image.fromarray((rgb * 255).astype(np.uint8))


# Cohort B is written with the real CRC-5000 folder names, so the smoke test
# exercises the label-harmonisation code path rather than bypassing it.
SHARED_TO_CRC5000_FOLDER = {
    "TUM": "01_TUMOR",
    "STR": "02_STROMA",
    "LYM": "04_LYMPHO",
    "DEB": "05_DEBRIS",
    "NORM": "06_MUCOSA",
    "ADI": "07_ADIPOSE",
    "BACK": "08_EMPTY",
}


def build_cohort(out_dir: Path, n_per_class: int, size: int, seed: int,
                 stain_shift: tuple[float, float, float], groups: int,
                 style: str = "nct") -> None:
    rng = np.random.default_rng(seed)
    shift = np.asarray(stain_shift, dtype=np.float32)
    out_dir.mkdir(parents=True, exist_ok=True)

    for cls in SHARED_CLASSES:
        folder = cls if style == "nct" else SHARED_TO_CRC5000_FOLDER[cls]
        cdir = out_dir / folder
        cdir.mkdir(exist_ok=True)
        for i in range(n_per_class):
            # Group id mimics the slide id, so group_split has something to split on.
            gid = f"SLIDE{i % groups:03d}"
            make_patch(cls, size, rng, shift).save(cdir / f"{cls}-{gid}-{i:04d}.png")
    print(f"[synthetic] {out_dir}  ({n_per_class} x {len(SHARED_CLASSES)} patches, "
          f"{style} folder names)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Create synthetic stand-in cohorts.")
    ap.add_argument("--root", default="data/synthetic")
    ap.add_argument("--n-per-class", type=int, default=24)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root)
    # Cohort A: training cohort and its patient-disjoint external test set.
    build_cohort(root / "A_train", args.n_per_class, args.size, args.seed,
                 (1.0, 1.0, 1.0), groups=6)
    build_cohort(root / "A_external", max(8, args.n_per_class // 3), args.size,
                 args.seed + 1, (1.02, 0.98, 1.01), groups=4)
    # Cohort B: a different cohort, with a visibly different stain palette and
    # the CRC-5000 folder naming, so harmonisation is exercised.
    build_cohort(root / "B", max(8, args.n_per_class // 3), args.size,
                 args.seed + 2, (0.88, 1.08, 0.94), groups=4, style="crc5000")
    print("\nSynthetic cohorts ready. This proves the pipeline runs; it is not a result.")


if __name__ == "__main__":
    main()
