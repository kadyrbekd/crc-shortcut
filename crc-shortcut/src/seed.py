"""Deterministic seeding for reproducible runs."""
from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and Torch, and pin cuDNN to deterministic kernels."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:  # torch optional for the colour-only control
        pass


def worker_init_fn(worker_id: int) -> None:
    """Give each DataLoader worker its own reproducible seed."""
    seed = (int(os.environ.get("PYTHONHASHSEED", 0)) + worker_id) % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)
