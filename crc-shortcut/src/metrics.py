from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from .labels import SHARED_CLASSES


def core_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Balanced accuracy and macro-F1 are the headline pair.

    Raw accuracy is not reported as a headline: the classes are imbalanced, so it
    rewards getting the majority classes right and hides the rest.
    """
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }


def per_class_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return classification_report(
        y_true,
        y_pred,
        labels=list(range(len(SHARED_CLASSES))),
        target_names=SHARED_CLASSES,
        output_dict=True,
        zero_division=0,
    )


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(len(SHARED_CLASSES))))


def generalisation_gap(internal: float, external: float) -> float:
    """Internal validation minus external cohort, in percentage points.

    The number this project exists to report. A model that scores 99 internally
    and 92 externally has a gap of 7 points, and the 99 is the misleading figure.
    """
    return float((internal - external) * 100.0)


def retention_ratio(baseline_score: float, perturbed_score: float) -> float:
    """Fraction of performance surviving a perturbation.

    Low retention under grayscale means the model was reading colour rather than
    morphology. Reported as a ratio so the two architectures are comparable even
    though their absolute scores differ.
    """
    if baseline_score <= 0:
        return float("nan")
    return float(perturbed_score / baseline_score)


def abstention_curve(
    y_true: np.ndarray, probs: np.ndarray, thresholds: np.ndarray | None = None
) -> list[dict[str, float]]:
    """Accuracy on retained patches as a function of the confidence cut-off."""
    if thresholds is None:
        thresholds = np.linspace(0.0, 0.99, 100)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)

    rows = []
    for t in thresholds:
        keep = conf >= t
        n_keep = int(keep.sum())
        rows.append(
            {
                "threshold": float(t),
                "abstain_rate": float(1.0 - n_keep / len(y_true)),
                "accuracy_on_retained": (
                    float((y_true[keep] == pred[keep]).mean()) if n_keep else float("nan")
                ),
                "n_retained": n_keep,
            }
        )
    return rows


def select_abstention_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    target_accuracy: float = 0.97,
    max_abstain: float = 0.10,
) -> dict[str, float] | None:
    """Lowest threshold reaching ``target_accuracy`` within the abstention budget.

    Chosen on validation data only, then applied unchanged to the test cohorts.
    """
    for row in abstention_curve(y_true, probs):
        if (
            row["abstain_rate"] <= max_abstain
            and row["accuracy_on_retained"] >= target_accuracy
        ):
            return row
    return None
