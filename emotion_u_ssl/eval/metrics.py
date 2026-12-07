"""Classification and probability calibration metrics for SER."""

from typing import Dict, List

import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accuracies = (preds == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_classification_metrics(
    logits: np.ndarray, labels: np.ndarray, num_classes: int = 4
) -> Dict:
    """Compute WA, UA, Macro-F1, NLL, ECE, and confusion matrix."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    preds = np.argmax(logits, axis=1)

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for y_true, y_pred in zip(labels, preds):
        cm[y_true, y_pred] += 1

    wa = float(np.mean(preds == labels))

    recalls: List[float] = []
    f1s: List[float] = []
    for c in range(num_classes):
        tp = float(cm[c, c])
        fn = float(np.sum(cm[c, :]) - tp)
        fp = float(np.sum(cm[:, c]) - tp)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        recalls.append(recall)
        f1s.append(f1)

    ua = float(np.mean(recalls))
    macro_f1 = float(np.mean(f1s))

    probs = _softmax(logits)
    eps = 1.0e-12
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(labels)), labels], eps, 1.0))))
    ece = compute_ece(probs, labels, n_bins=15)

    return {
        "wa": wa,
        "ua": ua,
        "macro_f1": macro_f1,
        "nll": nll,
        "ece": ece,
        "per_class_recall": recalls,
        "confusion_matrix": cm.tolist(),
    }
