"""Unit tests for the pieces most likely to break silently.

Leakage and label harmonisation are the two failure modes that would invalidate
every result without throwing an error, so they get the most coverage.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import Sample, balanced_subset, class_weights, group_split  # noqa: E402
from src.labels import SHARED_CLASSES, folder_to_shared  # noqa: E402
from src.metrics import (  # noqa: E402
    core_metrics,
    generalisation_gap,
    retention_ratio,
    select_abstention_threshold,
)


# ----------------------------------------------------------- labels
def test_label_harmonisation_maps_both_cohorts_to_same_space():
    assert folder_to_shared("TUM", "nct") == "TUM"
    assert folder_to_shared("01_TUMOR", "crc5000") == "TUM"
    assert folder_to_shared("06_MUCOSA", "crc5000") == "NORM"
    assert folder_to_shared("NORM", "nct") == "NORM"


def test_unmappable_classes_are_dropped_not_guessed():
    # Silently mapping these to a near-neighbour would corrupt the comparison.
    assert folder_to_shared("MUC", "nct") is None
    assert folder_to_shared("MUS", "nct") is None
    assert folder_to_shared("03_COMPLEX", "crc5000") is None


def test_shared_space_is_seven_classes():
    assert len(SHARED_CLASSES) == 7
    assert SHARED_CLASSES == sorted(SHARED_CLASSES)


# ----------------------------------------------------------- leakage
def _fake(n_groups: int = 10, per_group: int = 5) -> list[Sample]:
    return [
        Sample(f"/tmp/g{g}_{i}.png", (g + i) % len(SHARED_CLASSES), f"SLIDE{g}")
        for g in range(n_groups)
        for i in range(per_group)
    ]


def test_split_never_puts_a_slide_on_both_sides():
    train, val = group_split(_fake(), val_fraction=0.3, seed=0)
    assert {s.group for s in train}.isdisjoint({s.group for s in val})
    assert len(train) + len(val) == 50


def test_split_is_deterministic_under_a_seed():
    a, _ = group_split(_fake(), 0.3, seed=7)
    b, _ = group_split(_fake(), 0.3, seed=7)
    assert [s.path for s in a] == [s.path for s in b]


def test_different_seeds_give_different_splits():
    a, _ = group_split(_fake(40), 0.3, seed=0)
    b, _ = group_split(_fake(40), 0.3, seed=1)
    assert [s.path for s in a] != [s.path for s in b]


# ----------------------------------------------------------- sampling
def test_balanced_subset_caps_every_class():
    samples = [
        Sample(f"/tmp/{c}_{i}.png", c, f"g{i}")
        for c in range(len(SHARED_CLASSES))
        for i in range(30)
    ]
    out = balanced_subset(samples, per_class=5, seed=0)
    counts = {c: 0 for c in range(len(SHARED_CLASSES))}
    for s in out:
        counts[s.label] += 1
    assert set(counts.values()) == {5}


def test_class_weights_favour_rare_classes():
    samples = [Sample(f"/tmp/a{i}.png", 0, "g") for i in range(100)]
    samples += [Sample(f"/tmp/b{i}.png", 1, "g") for i in range(10)]
    w = class_weights(samples)
    assert w[1] > w[0]


# ----------------------------------------------------------- metrics
def test_core_metrics_on_a_perfect_prediction():
    y = np.array([0, 1, 2, 3, 4, 5, 6])
    m = core_metrics(y, y.copy())
    assert m["accuracy"] == pytest.approx(1.0)
    assert m["macro_f1"] == pytest.approx(1.0)


def test_generalisation_gap_sign_and_scale():
    # 99% internal, 92% external -> a 7-point gap.
    assert generalisation_gap(0.99, 0.92) == pytest.approx(7.0, abs=1e-6)


def test_retention_ratio_detects_a_colour_dependent_model():
    # Score halves when colour is removed -> the model was reading colour.
    assert retention_ratio(0.90, 0.45) == pytest.approx(0.5)
    assert retention_ratio(0.90, 0.90) == pytest.approx(1.0)


def test_abstention_threshold_respects_its_budget():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 7, size=400)
    probs = np.full((400, 7), 0.02)
    probs[np.arange(400), y] = 0.88  # confident and correct
    wrong = rng.choice(400, 60, replace=False)
    probs[wrong] = 1.0 / 7.0  # unconfident, so abstention should catch them

    sel = select_abstention_threshold(y, probs, target_accuracy=0.95, max_abstain=0.25)
    assert sel is not None
    assert sel["abstain_rate"] <= 0.25
    assert sel["accuracy_on_retained"] >= 0.95


def test_abstention_returns_none_when_target_unreachable():
    y = np.zeros(50, dtype=int)
    probs = np.full((50, 7), 1.0 / 7.0)
    probs[:, 1] = 0.9  # always confidently wrong
    assert select_abstention_threshold(y, probs, 0.99, 0.05) is None


# ----------------------------------------------------- device handling
def test_count_macs_builds_its_dummy_on_the_model_device():
    """Regression: a CPU dummy against CUDA weights raised a RuntimeError and
    crashed evaluation *after* the expensive accuracy pass, losing the run."""
    import inspect

    from src.models import count_macs

    src = inspect.getsource(count_macs)
    assert "next(model.parameters()).device" in src
    assert "device=device" in src


def test_efficiency_failure_cannot_discard_a_completed_evaluation():
    """The accuracy numbers are the expensive part; a measurement failure must
    be recorded, not raised."""
    import inspect

    from src.evaluate import run_evaluation

    src = inspect.getsource(run_evaluation)
    eff = src.split("# ---- efficiency")[1]
    assert "try:" in eff and "except Exception" in eff
    assert 'report["efficiency"] = {' in eff
