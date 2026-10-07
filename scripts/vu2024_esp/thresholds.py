"""Operating-point rule shared by evaluate.py and export_tflite.py (numpy only: both envs)."""

from __future__ import annotations

import numpy as np


def pick_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Highest-F1 threshold on the given (validation) scores; ties go to the higher
    threshold, i.e. fewer false alarms. Positives are `score >= threshold`."""
    best_f1, best_t = -1.0, float("inf")
    for t in np.unique(scores):
        pred = scores >= t
        tp = int((pred & (labels == 1)).sum())
        f1 = 2 * tp / (pred.sum() + labels.sum()) if (pred.sum() + labels.sum()) else 0.0
        if f1 > best_f1 or (f1 == best_f1 and t > best_t):
            best_f1, best_t = f1, float(t)
    return best_t
