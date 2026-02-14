"""
Common evaluation metrics.

Provides standard metrics computed from recorded events: accuracy,
bootstrap confidence intervals, confusion matrices, precision, recall,
and F-scores.

In the OpenAI Evals codebase:
    evals/metrics.py - get_accuracy (L12-18), get_bootstrap_accuracy_std,
    get_confusion_matrix, compute_precision, compute_recall, compute_f_score
"""

import logging
from typing import Any, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


def get_accuracy(events: Sequence[Any]) -> float:
    """Compute accuracy from a sequence of match events.

    Calculates the fraction of events where "correct" is True.

    In the source: evals/metrics.py:L12-18

    Args:
        events: Sequence of Event objects or dicts with a "correct" field
                in their data. Events can be Event dataclass instances
                (with .data attribute) or plain dicts.

    Returns:
        Accuracy as a float between 0.0 and 1.0.
    """
    if not events:
        return 0.0

    correct = 0
    total = 0
    for event in events:
        data = event.data if hasattr(event, "data") else event
        if "correct" in data:
            total += 1
            if data["correct"]:
                correct += 1

    return correct / total if total > 0 else 0.0


def get_bootstrap_accuracy_std(
    events: Sequence[Any],
    num_samples: int = 1000,
) -> float:
    """Compute bootstrap standard deviation of accuracy.

    Resamples the match events with replacement and computes accuracy
    for each bootstrap sample. Returns the standard deviation across
    all bootstrap samples.

    Args:
        events: Sequence of match events.
        num_samples: Number of bootstrap iterations.

    Returns:
        Standard deviation of bootstrapped accuracy estimates.
    """
    if not events:
        return 0.0

    corrects = []
    for event in events:
        data = event.data if hasattr(event, "data") else event
        if "correct" in data:
            corrects.append(1.0 if data["correct"] else 0.0)

    if not corrects:
        return 0.0

    arr = np.array(corrects)
    bootstrap_accuracies = []
    rng = np.random.default_rng(seed=42)

    for _ in range(num_samples):
        sample = rng.choice(arr, size=len(arr), replace=True)
        bootstrap_accuracies.append(np.mean(sample))

    return float(np.std(bootstrap_accuracies))


def compute_precision(
    true_positives: int,
    false_positives: int,
) -> float:
    """Compute precision: TP / (TP + FP).

    Args:
        true_positives: Number of true positive predictions.
        false_positives: Number of false positive predictions.

    Returns:
        Precision as a float between 0.0 and 1.0.
    """
    total = true_positives + false_positives
    return true_positives / total if total > 0 else 0.0


def compute_recall(
    true_positives: int,
    false_negatives: int,
) -> float:
    """Compute recall: TP / (TP + FN).

    Args:
        true_positives: Number of true positive predictions.
        false_negatives: Number of false negative predictions.

    Returns:
        Recall as a float between 0.0 and 1.0.
    """
    total = true_positives + false_negatives
    return true_positives / total if total > 0 else 0.0


def compute_f_score(
    precision: float,
    recall: float,
    beta: float = 1.0,
) -> float:
    """Compute F-beta score from precision and recall.

    The F-beta score is the weighted harmonic mean of precision and recall.
    With beta=1, it is the standard F1 score.

    Args:
        precision: Precision value.
        recall: Recall value.
        beta: Weight of recall relative to precision.

    Returns:
        F-beta score as a float between 0.0 and 1.0.
    """
    if precision + recall == 0:
        return 0.0
    beta_sq = beta ** 2
    return (1 + beta_sq) * precision * recall / (beta_sq * precision + recall)
