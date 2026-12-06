"""Shared paths and constants for the Digit Recognition project.

Sab files yahin se paths import karti hain, taaki Windows/Linux dono par
koi path galat na ho.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"
ASSETS_DIR = BASE_DIR / "assets"

MODEL_PATH = MODEL_DIR / "digit_cnn.keras"
HISTORY_CSV = MODEL_DIR / "training_history.csv"
METRICS_JSON = MODEL_DIR / "metrics.json"

CURVES_PNG = ASSETS_DIR / "training_curves.png"
CONFUSION_PNG = ASSETS_DIR / "confusion_matrix.png"
MISCLASSIFIED_PNG = ASSETS_DIR / "misclassified_examples.png"

IMG_SIZE = 28
NUM_CLASSES = 10
CLASS_NAMES = [str(i) for i in range(NUM_CLASSES)]

__all__ = [
    "BASE_DIR", "MODEL_DIR", "ASSETS_DIR", "MODEL_PATH", "HISTORY_CSV",
    "METRICS_JSON", "CURVES_PNG", "CONFUSION_PNG", "MISCLASSIFIED_PNG",
    "IMG_SIZE", "NUM_CLASSES", "CLASS_NAMES",
]
