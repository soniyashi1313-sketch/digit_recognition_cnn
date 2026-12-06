"""Model evaluation: accuracy, loss, confusion matrix, graphs.

Alag se chalane ke liye (project root se):
    python -m evaluation.evaluate
ya
    python evaluation/evaluate.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

# Direct "python evaluation/evaluate.py" chalane par bhi imports kaam karein
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")  # window kholne ki jagah seedha file mein save karo
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from utils import (
    ASSETS_DIR,
    CLASS_NAMES,
    CONFUSION_PNG,
    CURVES_PNG,
    HISTORY_CSV,
    METRICS_JSON,
    MISCLASSIFIED_PNG,
    MODEL_DIR,
    MODEL_PATH,
)


# ----------------------------------------------------------------------
# Core evaluation
# ----------------------------------------------------------------------
def evaluate_model(model: Any, x_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
    """Test data par loss, accuracy, confusion matrix aur report nikalo."""
    results = model.evaluate(x_test, y_test, verbose=0)
    loss, accuracy = float(results[0]), float(results[1])

    probabilities = np.asarray(model.predict(x_test, verbose=0))
    y_pred = np.argmax(probabilities, axis=1)

    labels = list(range(len(CLASS_NAMES)))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    report = classification_report(
        y_test, y_pred, labels=labels, target_names=CLASS_NAMES,
        output_dict=True, zero_division=0,
    )
    report_text = classification_report(
        y_test, y_pred, labels=labels, target_names=CLASS_NAMES,
        digits=4, zero_division=0,
    )
    return {
        "loss": loss,
        "accuracy": accuracy,
        "y_pred": y_pred,
        "confusion_matrix": cm,
        "report": report,
        "report_text": report_text,
    }


# ----------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------
def plot_confusion_matrix(cm: np.ndarray, path: Path = CONFUSION_PNG) -> Path:
    """Confusion matrix ki image save karo."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Confusion Matrix (MNIST Test Set)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Digit")
    ax.set_ylabel("True Digit")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)

    threshold = cm.max() / 2.0 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]), ha="center", va="center", fontsize=9,
                color="white" if cm[i, j] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_training_curves(history: pd.DataFrame, path: Path = CURVES_PNG) -> Path:
    """Accuracy aur loss ke training graphs save karo."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = history["epoch"] if "epoch" in history.columns else range(1, len(history) + 1)

    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax_acc.plot(epochs, history["accuracy"], marker="o", label="Training")
    if "val_accuracy" in history.columns:
        ax_acc.plot(epochs, history["val_accuracy"], marker="o", label="Validation")
    ax_acc.set_title("Model Accuracy", fontweight="bold")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.grid(alpha=0.3)
    ax_acc.legend()

    ax_loss.plot(epochs, history["loss"], marker="o", label="Training")
    if "val_loss" in history.columns:
        ax_loss.plot(epochs, history["val_loss"], marker="o", label="Validation")
    ax_loss.set_title("Model Loss", fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(alpha=0.3)
    ax_loss.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_misclassified(
    x_test: np.ndarray, y_test: np.ndarray, y_pred: np.ndarray,
    path: Path = MISCLASSIFIED_PNG, max_images: int = 12,
) -> Optional[Path]:
    """Galat predict hui images ka grid save karo (agar koi galti ho)."""
    wrong = np.where(y_test != y_pred)[0]
    if wrong.size == 0:
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    shown = wrong[:max_images]
    cols = 6
    rows = int(np.ceil(len(shown) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2.3 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, idx in zip(axes, shown):
        ax.imshow(np.squeeze(x_test[idx]), cmap="gray")
        ax.set_title(f"True {y_test[idx]} / Pred {y_pred[idx]}", fontsize=9, color="crimson")
    fig.suptitle("Misclassified Examples", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------
# Saving metrics
# ----------------------------------------------------------------------
def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialise {type(value)}")


def save_metrics(
    results: Dict[str, Any], path: Path = METRICS_JSON,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Metrics ko JSON file mein save karo (Streamlit dashboard isse padhta hai)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    report = results["report"]
    per_class = {
        name: {
            "precision": report[name]["precision"],
            "recall": report[name]["recall"],
            "f1_score": report[name]["f1-score"],
            "support": report[name]["support"],
        }
        for name in CLASS_NAMES
    }
    payload: Dict[str, Any] = {
        "test_accuracy": results["accuracy"],
        "test_loss": results["loss"],
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": per_class,
        "confusion_matrix": results["confusion_matrix"],
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if extra:
        payload.update(extra)

    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=_json_default)
    return path


def run_evaluation(
    model: Any, x_test: np.ndarray, y_test: np.ndarray,
    history: Optional[pd.DataFrame] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Poora evaluation chalao aur saari files save karo."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    results = evaluate_model(model, x_test, y_test)
    plot_confusion_matrix(results["confusion_matrix"])
    plot_misclassified(x_test, y_test, results["y_pred"])
    if history is not None and len(history) > 0:
        plot_training_curves(history)
    save_metrics(results, extra=extra)

    report_path = MODEL_DIR / "classification_report.txt"
    report_path.write_text(results["report_text"], encoding="utf-8")
    return results


def main() -> None:
    """Saved model load karke MNIST test set par evaluate karo."""
    if not MODEL_PATH.exists():
        print(f"[ERROR] Model nahi mila: {MODEL_PATH}")
        print("Pehle model train karo:  python train_model.py")
        sys.exit(1)

    from tensorflow import keras  # lazy import
    from utils.preprocessing import load_mnist

    print("Model load ho raha hai...")
    model = keras.models.load_model(MODEL_PATH)
    _, (x_test, y_test) = load_mnist()

    history = pd.read_csv(HISTORY_CSV) if HISTORY_CSV.exists() else None
    results = run_evaluation(model, x_test, y_test, history=history)

    print(f"\nTest Accuracy : {results['accuracy'] * 100:.2f}%")
    print(f"Test Loss     : {results['loss']:.4f}\n")
    print(results["report_text"])
    print(f"Graphs yahan save hue: {ASSETS_DIR}")


if __name__ == "__main__":
    main()
