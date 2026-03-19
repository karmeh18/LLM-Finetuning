"""
metrics.py
----------
Evaluation metrics for multi-class text classification.

Why F1 over Accuracy?
    Accuracy = correct / total. Fine when classes are balanced.
    F1 = harmonic mean of Precision and Recall. Better when classes
    are imbalanced — e.g. if 80% of samples are "complaint", a model
    that always predicts "complaint" gets 80% accuracy but F1 ≈ 0.44.

    We use weighted F1: averages per-class F1, weighted by class frequency.
    This accounts for class imbalance while rewarding overall balance.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from typing import List, Dict, Optional


LABEL_NAMES = {
    0: "Complaint",
    1: "Compliment",
    2: "Enquiry",
    3: "Suggestion",
}


def compute_metrics(
    y_true: List[int],
    y_pred: List[int],
    label_names: Optional[Dict[int, str]] = None,
) -> Dict[str, float]:
    """
    Compute accuracy, weighted F1, and per-class F1 scores.

    Args:
        y_true:      Ground truth integer labels.
        y_pred:      Predicted integer labels.
        label_names: Optional dict mapping int → class name string.

    Returns:
        Dict with keys: accuracy, f1_weighted, f1_macro, per_class_f1.
    """
    lnames = label_names or LABEL_NAMES
    names  = [lnames.get(i, str(i)) for i in sorted(lnames.keys())]

    accuracy    = accuracy_score(y_true, y_pred)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_macro    = f1_score(y_true, y_pred, average="macro",    zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None,      zero_division=0)

    per_class = {
        names[i]: round(float(f1_per_class[i]), 4)
        for i in range(len(f1_per_class))
        if i < len(names)
    }

    return {
        "accuracy":    round(accuracy,    4),
        "f1_weighted": round(f1_weighted, 4),
        "f1_macro":    round(f1_macro,    4),
        "per_class_f1": per_class,
    }


def print_classification_report(
    y_true: List[int],
    y_pred: List[int],
    label_names: Optional[Dict[int, str]] = None,
) -> None:
    """Print sklearn's full classification report."""
    lnames = label_names or LABEL_NAMES
    names  = [lnames.get(i, str(i)) for i in sorted(lnames.keys())]
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=names, zero_division=0))


def plot_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    label_names: Optional[Dict[int, str]] = None,
    save_path: Optional[str] = None,
    title: str = "Confusion Matrix",
) -> None:
    """
    Plot and optionally save a confusion matrix heatmap.

    Rows = actual class, Columns = predicted class.
    Diagonal = correct predictions.
    Off-diagonal = misclassifications.

    Args:
        y_true:      Ground truth labels.
        y_pred:      Predicted labels.
        label_names: Dict mapping int → class name.
        save_path:   File path to save the figure (None = show interactively).
        title:       Plot title.
    """
    lnames = label_names or LABEL_NAMES
    names  = [lnames.get(i, str(i)) for i in sorted(lnames.keys())]

    cm = confusion_matrix(y_true, y_pred)
    cm_normalised = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Raw counts
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=names, yticklabels=names,
        ax=axes[0], linewidths=0.5,
    )
    axes[0].set_title(f"{title} — Counts")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    # Normalised (row-wise %)
    sns.heatmap(
        cm_normalised, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=names, yticklabels=names,
        ax=axes[1], linewidths=0.5, vmin=0, vmax=1,
    )
    axes[1].set_title(f"{title} — Normalised")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Confusion matrix saved to '{save_path}'")
    else:
        plt.show()

    plt.close()


def plot_training_curves(
    train_losses: List[float],
    val_losses:   List[float],
    val_f1s:      List[float],
    save_path: Optional[str] = None,
) -> None:
    """
    Plot training loss, validation loss, and validation F1 across epochs.

    Used to diagnose:
    - Overfitting: train loss falling while val loss rises
    - Underfitting: both losses still falling at the last epoch
    - Good fit: both losses converging, F1 plateauing

    Args:
        train_losses: Training loss per epoch.
        val_losses:   Validation loss per epoch.
        val_f1s:      Validation weighted F1 per epoch.
        save_path:    File path to save the figure (None = show).
    """
    epochs = list(range(1, len(train_losses) + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Loss curves
    ax1.plot(epochs, train_losses, "b-o", label="Train Loss", markersize=4)
    ax1.plot(epochs, val_losses,   "r-o", label="Val Loss",   markersize=4)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("CrossEntropy Loss")
    ax1.set_title("Training vs Validation Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # F1 curve
    ax2.plot(epochs, val_f1s, "g-o", label="Val F1 (weighted)", markersize=4)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Weighted F1 Score")
    ax2.set_title("Validation F1 Score")
    ax2.set_ylim(0, 1)
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Training curves saved to '{save_path}'")
    else:
        plt.show()

    plt.close()
