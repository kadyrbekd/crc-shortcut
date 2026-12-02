from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .labels import (
    CLASS_TO_IDX,
    CRC5000_TO_SHARED,
    NCT_TO_SHARED,
    SHARED_CLASSES,
    folder_to_shared,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_EXT = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


# --------------------------------------------------------------------------
# Indexing
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Sample:
    path: str
    label: int
    group: str  # slide / patient group id, used to prevent leakage


def _nct_group(path: Path) -> str:
    """NCT-CRC-HE encodes the source slide in the filename.

    Files look like ``TUM-TCGA-ACRLPXVZ.tif``; the trailing token identifies the
    originating slide, so grouping on it keeps near-duplicate patches from the
    same slide out of both sides of a split.
    """
    stem = path.stem
    parts = stem.split("-")
    return parts[-1] if len(parts) >= 2 else stem


def _crc5000_group(path: Path) -> str:
    """CRC-5000 does not publish slide ids, so each file is its own group."""
    return path.stem


def resolve_root(root: str | Path, dataset: str, max_depth: int = 4) -> Path:
    root = Path(root)
    for _ in range(max_depth):
        subdirs = [p for p in root.iterdir() if p.is_dir()]
        if any(folder_to_shared(d.name, dataset) for d in subdirs):
            return root
        if len(subdirs) == 1:
            root = subdirs[0]
            continue
        break
    return root


def index_dataset(root: str | Path, dataset: str) -> list[Sample]:
    """Walk ``root`` and return the samples whose class survives harmonisation."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"{root} does not exist. Run `make data` (or src/download.py) first."
        )

    resolved = resolve_root(root, dataset)
    if resolved != root:
        print(f"[data] descended into {resolved} (archive unzipped into a "
              f"nested folder)")
    root = resolved

    group_fn = _nct_group if dataset == "nct" else _crc5000_group
    samples: list[Sample] = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        shared = folder_to_shared(class_dir.name, dataset)
        if shared is None:
            continue  # class has no counterpart in the other cohort
        label = CLASS_TO_IDX[shared]
        for img in sorted(class_dir.rglob("*")):
            if img.suffix.lower() in IMG_EXT:
                samples.append(Sample(str(img), label, group_fn(img)))

    if not samples:
        present = sorted(p.name for p in root.iterdir() if p.is_dir())[:20]
        expected = sorted(
            k for k, v in (
                NCT_TO_SHARED if dataset == "nct" else CRC5000_TO_SHARED
            ).items() if v
        )
        raise RuntimeError(
            f"No images found under {root} for dataset '{dataset}'.\n"
            f"  directories actually present: {present or '(none)'}\n"
            f"  class folders expected:       {expected}\n"
            f"  If the names look right but are deeper in the tree, pass the "
            f"folder that directly contains them as `root` in the config."
        )
    return samples


def class_counts(samples: list[Sample]) -> dict[str, int]:
    counts = {c: 0 for c in SHARED_CLASSES}
    for s in samples:
        counts[SHARED_CLASSES[s.label]] += 1
    return counts


# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------
def _stable_hash(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def group_split(
    samples: list[Sample], val_fraction: float = 0.1, seed: int = 0
) -> tuple[list[Sample], list[Sample]]:
    """Split by group, never by sample.

    Patches cut from one slide are near-duplicates. A random split puts copies of
    the same tissue on both sides and inflates validation accuracy, so the split
    is made over group ids instead.
    """
    groups = sorted({s.group for s in samples})
    rng = np.random.default_rng(seed)
    shuffled = list(groups)
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * val_fraction)))
    val_groups = set(shuffled[:n_val])

    train = [s for s in samples if s.group not in val_groups]
    val = [s for s in samples if s.group in val_groups]
    return train, val


def balanced_subset(
    samples: list[Sample], per_class: int, seed: int = 0
) -> list[Sample]:
    """Stratified cap of ``per_class`` samples per class, for the search phase."""
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[Sample]] = {}
    for s in samples:
        by_class.setdefault(s.label, []).append(s)

    out: list[Sample] = []
    for label, items in sorted(by_class.items()):
        idx = rng.permutation(len(items))[:per_class]
        out.extend(items[i] for i in idx)
    rng.shuffle(out)
    return out


# --------------------------------------------------------------------------
# Transforms
# --------------------------------------------------------------------------
def build_transforms(
    train: bool,
    img_size: int = 224,
    augment: str = "medium",
    perturbation: str = "none",
):

    from torchvision import transforms as T

    ops: list = []
    if train:
        ops.append(T.RandomResizedCrop(img_size, scale=(0.7, 1.0)))
        ops.append(T.RandomHorizontalFlip())
        ops.append(T.RandomVerticalFlip())
        # Tissue has no canonical orientation, so 90-degree rotations are valid.
        ops.append(T.RandomApply([T.RandomRotation((90, 90))], p=0.5))
        strength = {"light": 0.05, "medium": 0.15, "heavy": 0.3}[augment]
        if strength > 0:
            ops.append(
                T.ColorJitter(
                    brightness=strength,
                    contrast=strength,
                    saturation=strength,
                    hue=strength / 3,
                )
            )
    else:
        ops.append(T.Resize(int(img_size * 1.14)))
        ops.append(T.CenterCrop(img_size))

    if perturbation == "grayscale":
        ops.append(T.Grayscale(num_output_channels=3))
    elif perturbation == "stain":
        ops.append(T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.6, hue=0.15))

    ops.append(T.ToTensor())
    ops.append(T.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return T.Compose(ops)


# --------------------------------------------------------------------------
# Dataset object
# --------------------------------------------------------------------------
class PatchDataset(Dataset):
    def __init__(self, samples: list[Sample], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        s = self.samples[i]
        img = Image.open(s.path).convert("RGB")
        return self.transform(img), s.label


def make_loader(
    samples: list[Sample],
    transform,
    batch_size: int = 64,
    shuffle: bool = False,
    num_workers: int = 2,
) -> DataLoader:
    from .seed import worker_init_fn

    return DataLoader(
        PatchDataset(samples, transform),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=worker_init_fn,
        drop_last=False,
    )


def class_weights(samples: list[Sample]) -> torch.Tensor:
    """Inverse-frequency weights, normalised to mean 1."""
    counts = np.zeros(len(SHARED_CLASSES), dtype=np.float64)
    for s in samples:
        counts[s.label] += 1
    counts = np.maximum(counts, 1.0)
    w = counts.sum() / (len(SHARED_CLASSES) * counts)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def save_index(samples: list[Sample], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump([s.__dict__ for s in samples], f)


def load_index(path: str | Path) -> list[Sample]:
    with open(path) as f:
        return [Sample(**d) for d in json.load(f)]
