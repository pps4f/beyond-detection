"""Small NumPy implementations of binary ranking metrics."""

from __future__ import annotations

import numpy as np


def binary_metrics(labels, scores) -> dict[str, float]:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positives = labels == 1
    negatives = labels == 0
    n_pos, n_neg = int(positives.sum()), int(negatives.sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Binary metrics require at least one positive and one negative example")

    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    sorted_scores = scores[order]
    # AP is computed at the end of each tied-score group.
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
    cumulative_true = np.cumsum(sorted_labels == 1)[ends]
    cumulative_count = ends + 1
    average_precision = float(
        np.sum((cumulative_true / cumulative_count) * np.diff(np.r_[0, cumulative_true])) / n_pos
    )

    # Mann–Whitney rank statistic, assigning average rank to score ties.
    ascending = np.argsort(scores, kind="mergesort")
    sorted_ascending = scores[ascending]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and sorted_ascending[j] == sorted_ascending[i]:
            j += 1
        ranks[ascending[i:j]] = (i + 1 + j) / 2.0
        i = j
    auc = float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    accuracy = float(np.mean((scores >= 0.5) == positives))
    return {"accuracy": accuracy, "average_precision": average_precision, "auc": auc}
