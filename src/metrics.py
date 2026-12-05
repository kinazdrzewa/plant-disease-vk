"""Metryki oraz odrzucanie niepewnych predykcji."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def report(y_true, y_pred, n_classes):
    # średnie liczone po klasach obecnych w zbiorze testowym
    labels = sorted(set(int(y) for y in y_true))
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f1),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(n_classes)).tolist(),
    }


def pick_threshold(confidence, correct, target=0.9):
    """Najniższy próg, przy którym trafność przyjętych odpowiedzi >= target.

    Dobierać TYLKO na walidacji. Zwraca None, gdy celu nie da się osiągnąć.
    """
    confidence, correct = np.asarray(confidence), np.asarray(correct, dtype=float)
    for t in np.unique(confidence):
        if correct[confidence >= t].mean() >= target:
            return float(t)
    return None


def selective(confidence, correct, threshold):
    """Pokrycie (jaka część dostaje odpowiedź) i trafność na tej części."""
    confidence, correct = np.asarray(confidence), np.asarray(correct, dtype=float)
    keep = confidence >= threshold
    return {
        "threshold": float(threshold),
        "coverage": float(keep.mean()),
        "accuracy_on_accepted": float(correct[keep].mean()) if keep.any() else None,
    }
