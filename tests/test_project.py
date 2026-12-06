"""Simple smoke tests - bina pytest ke bhi chalte hain:

    python tests/test_project.py

TensorFlow ki zaroorat nahi: model ki jagah ek chhota dummy model use hota hai.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from PIL import Image

from evaluation import evaluate as ev
from utils.preprocessing import predict_digit, preprocess_image

SAMPLES = ROOT / "assets" / "sample_digits"


class DummyModel:
    """Keras jaisa interface: evaluate() aur predict()."""

    def __init__(self, n_classes: int = 10):
        self.n = n_classes

    def predict(self, x, verbose=0, **kwargs):
        # Image ke total brightness se "pseudo" class chuno (sirf pipeline test ke liye)
        flat = x.reshape(len(x), -1)
        labels = (flat.sum(axis=1).astype(int)) % self.n
        probs = np.full((len(x), self.n), 0.02, dtype="float32")
        probs[np.arange(len(x)), labels] = 0.82
        return probs

    def evaluate(self, x, y, verbose=0):
        pred = self.predict(x).argmax(axis=1)
        return [0.5, float((pred == y).mean())]


def test_preprocess_shapes_and_range():
    for path in sorted(SAMPLES.glob("*.png")):
        model_input, display = preprocess_image(Image.open(path))
        assert model_input.shape == (1, 28, 28, 1), path.name
        assert model_input.dtype == np.float32
        assert 0.0 <= model_input.min() and model_input.max() <= 1.0
        assert display.shape == (28, 28) and display.dtype == np.uint8
        # MNIST-style: digit 20px box ke andar, background mostly black
        ys, xs = np.where(display > 0)
        assert (ys.max() - ys.min() + 1) <= 20 or (xs.max() - xs.min() + 1) <= 20
        assert (display > 0).mean() < 0.45, f"background black nahi: {path.name}"
        # center of mass lagbhag center mein
        total = display.sum()
        cy = (np.indices(display.shape)[0] * display).sum() / total
        cx = (np.indices(display.shape)[1] * display).sum() / total
        assert abs(cy - 14) < 2.5 and abs(cx - 14) < 2.5, (path.name, cy, cx)
    print("OK  preprocessing: shapes, range, centering")


def test_invert_variants_match():
    white = preprocess_image(Image.open(SAMPLES / "digit_7.png"))[1].astype(int)
    black = preprocess_image(Image.open(SAMPLES / "digit_7_black_background.png"))[1].astype(int)
    diff = np.abs(white - black).mean()
    assert diff < 8, f"auto-invert mismatch: {diff}"
    forced = preprocess_image(Image.open(SAMPLES / "digit_7.png"), invert=True)[1].astype(int)
    assert np.abs(white - forced).mean() < 1
    print("OK  preprocessing: auto-invert (white bg == black bg)")


def test_blank_image_raises():
    blank = Image.new("RGB", (100, 100), "white")
    try:
        preprocess_image(blank)
    except ValueError:
        print("OK  preprocessing: blank image -> ValueError")
        return
    raise AssertionError("blank image par error aana chahiye tha")


def test_predict_digit_interface():
    out = predict_digit(DummyModel(), Image.open(SAMPLES / "digit_5.png"))
    assert set(out) == {"digit", "confidence", "probabilities", "processed"}
    assert 0 <= out["digit"] <= 9 and 0 < out["confidence"] <= 100
    assert len(out["probabilities"]) == 10
    print("OK  predict_digit: output keys and ranges")


def test_evaluation_outputs():
    rng = np.random.default_rng(0)
    x = rng.random((200, 28, 28, 1)).astype("float32")
    y = rng.integers(0, 10, 200)
    history = pd.DataFrame({
        "epoch": [1, 2, 3], "accuracy": [0.8, 0.9, 0.95], "val_accuracy": [0.82, 0.9, 0.93],
        "loss": [0.6, 0.3, 0.2], "val_loss": [0.5, 0.3, 0.25],
    })
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        results = ev.evaluate_model(DummyModel(), x, y)
        assert results["confusion_matrix"].shape == (10, 10)
        assert results["confusion_matrix"].sum() == 200
        cm_path = ev.plot_confusion_matrix(results["confusion_matrix"], tmp / "cm.png")
        curves = ev.plot_training_curves(history, tmp / "curves.png")
        wrong = ev.plot_misclassified(x, y, results["y_pred"], tmp / "wrong.png")
        metrics = ev.save_metrics(results, tmp / "metrics.json", extra={"epochs_trained": 3})
        for p in (cm_path, curves, wrong, metrics):
            assert Path(p).exists() and Path(p).stat().st_size > 0, p
        import json
        data = json.loads(Path(metrics).read_text())
        assert {"test_accuracy", "test_loss", "per_class", "confusion_matrix"} <= set(data)
        assert len(data["per_class"]) == 10 and data["epochs_trained"] == 3
    print("OK  evaluation: confusion matrix, curves, misclassified, metrics.json")


if __name__ == "__main__":
    test_preprocess_shapes_and_range()
    test_invert_variants_match()
    test_blank_image_raises()
    test_predict_digit_interface()
    test_evaluation_outputs()
    print("\nSAB TESTS PASS HO GAYE")
