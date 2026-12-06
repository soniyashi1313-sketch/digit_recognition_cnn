"""
Model helpers for the Streamlit dashboard.

NOTE: Yeh file NAYI hai. Aapki existing utils/preprocessing.py ko touch nahi karti.
TensorFlow sirf tab import hota hai jab model load / metrics chahiye (lazy import).
"""
from __future__ import annotations

import base64
import csv
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"
EVAL_DIR = ROOT / "evaluation"
ASSETS_DIR = ROOT / "assets"
METRICS_CACHE = EVAL_DIR / "metrics_cache.json"
HISTORY_FILE = ASSETS_DIR / "prediction_history.json"
MAX_HISTORY = 50


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def find_model_path() -> Path | None:
    """model/ folder me sabse latest .keras ya .h5 file dhundhta hai."""
    if not MODEL_DIR.exists():
        return None
    files = list(MODEL_DIR.glob("*.keras")) + list(MODEL_DIR.glob("*.h5"))
    if not files:
        return None
    return max(files, key=lambda p: p.stat().st_mtime)


def load_cnn_model(path: Path):
    from tensorflow import keras  # lazy import

    return keras.models.load_model(str(path), compile=False)


def model_summary_text(model) -> str:
    lines: list[str] = []
    model.summary(print_fn=lambda s, *a, **k: lines.append(str(s)))
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Image preprocessing (MNIST style)
# --------------------------------------------------------------------------- #
def preprocess_image(img: Image.Image) -> tuple[np.ndarray, Image.Image]:
    """
    Kisi bhi uploaded image ko MNIST format (28x28, white digit on black) me badalta hai.
    Returns: (28x28 float32 array in 0..1, 28x28 PIL preview image)
    """
    img = ImageOps.exif_transpose(img)

    # Transparent PNG ko white background par rakho
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, rgba)

    arr = np.asarray(img.convert("L"), dtype=np.float32)

    # Agar background light hai (white paper, black ink) to invert karo
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if np.median(border) > 127:
        arr = 255.0 - arr

    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-3:
        raise ValueError("Image blank lag rahi hai - koi digit nahi mila.")
    arr = (arr - lo) / (hi - lo) * 255.0

    ys, xs = np.where(arr > 60)
    if len(ys) == 0:
        raise ValueError("Image me digit clearly dikh nahi raha.")
    arr = arr[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]

    # Aspect ratio maintain karke 20px box me fit karo
    h, w = arr.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    small = Image.fromarray(arr.astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS)

    canvas = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[top: top + new_h, left: left + new_w] = np.asarray(small, dtype=np.float32)

    # Center of mass ko center me lao (MNIST jaisa)
    total = canvas.sum()
    if total > 0:
        cy = (canvas.sum(axis=1) * np.arange(28)).sum() / total
        cx = (canvas.sum(axis=0) * np.arange(28)).sum() / total
        shift_y, shift_x = int(round(13.5 - cy)), int(round(13.5 - cx))
        canvas = np.roll(canvas, (shift_y, shift_x), axis=(0, 1))

    canvas = canvas / 255.0
    preview = Image.fromarray((canvas * 255).astype(np.uint8))
    return canvas.astype(np.float32), preview


def to_model_input(arr28: np.ndarray, input_shape) -> np.ndarray:
    """28x28 array ko model ke input shape me reshape karta hai (CNN ya Dense dono chalega)."""
    dims = tuple(int(d) for d in input_shape[1:] if d is not None)
    return arr28.reshape((1,) + dims).astype("float32")


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - np.max(z))
    return e / e.sum()


def predict_digit(model, arr28: np.ndarray) -> np.ndarray:
    """Returns 10 probabilities (sum = 1)."""
    x = to_model_input(arr28, model.input_shape)
    p = np.asarray(model.predict(x, verbose=0))[0].astype("float64")
    if p.min() < 0 or abs(p.sum() - 1.0) > 1e-3:  # logits aaye hon to
        p = softmax(p)
    return p


# --------------------------------------------------------------------------- #
# Real metrics (MNIST test set par)
# --------------------------------------------------------------------------- #
def compute_metrics(model) -> dict:
    from tensorflow.keras.datasets import mnist  # lazy import

    (_, _), (x_test, y_test) = mnist.load_data()
    x = x_test.astype("float32") / 255.0
    x = x.reshape((len(x),) + tuple(int(d) for d in model.input_shape[1:]))
    pred = np.argmax(model.predict(x, batch_size=512, verbose=0), axis=1)

    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (y_test, pred), 1)

    support = cm.sum(axis=1)
    tp = np.diag(cm)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros(10), where=cm.sum(axis=0) > 0)
    recall = np.divide(tp, support, out=np.zeros(10), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(10), where=(precision + recall) > 0)
    return {
        "accuracy": float((pred == y_test).mean()),
        "confusion_matrix": cm.tolist(),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "support": support.tolist(),
        "test_samples": int(len(y_test)),
    }


def load_or_compute_metrics(model, model_path: Path) -> dict:
    """Cache file use karta hai taaki har baar 10,000 images evaluate na karni pade."""
    stamp = {"model_name": model_path.name, "model_mtime": model_path.stat().st_mtime}
    try:
        if METRICS_CACHE.exists():
            cached = json.loads(METRICS_CACHE.read_text(encoding="utf-8"))
            if all(cached.get(k) == v for k, v in stamp.items()):
                return cached
    except Exception:
        pass
    metrics = compute_metrics(model)
    metrics.update(stamp)
    try:
        EVAL_DIR.mkdir(exist_ok=True)
        METRICS_CACHE.write_text(json.dumps(metrics), encoding="utf-8")
    except Exception:
        pass
    return metrics


def load_training_history() -> dict | None:
    """
    train_model.py ne agar history save ki ho to use padhta hai.
    Supported: history.json / training_history.json / history.csv / training_history.csv
    (model/, evaluation/, assets/ ya project root me).
    """
    names = ["history.json", "training_history.json", "history.csv", "training_history.csv"]
    for folder in (MODEL_DIR, EVAL_DIR, ASSETS_DIR, ROOT):
        for name in names:
            p = folder / name
            if not p.exists():
                continue
            try:
                if p.suffix == ".json":
                    raw = json.loads(p.read_text(encoding="utf-8"))
                else:
                    with p.open(newline="", encoding="utf-8") as f:
                        rows = list(csv.DictReader(f))
                    raw = {k: [float(r[k]) for r in rows if r.get(k) not in (None, "")]
                           for k in rows[0].keys()}
                return _normalise_history(raw)
            except Exception:
                continue
    return None


def _normalise_history(raw: dict) -> dict | None:
    def pick(*keys):
        for k in keys:
            if k in raw and len(raw[k]):
                return [float(v) for v in raw[k]]
        return None

    out = {
        "accuracy": pick("accuracy", "acc", "train_accuracy"),
        "val_accuracy": pick("val_accuracy", "val_acc"),
        "loss": pick("loss", "train_loss"),
        "val_loss": pick("val_loss"),
    }
    return out if out["accuracy"] else None


# --------------------------------------------------------------------------- #
# Prediction history (assets/prediction_history.json)
# --------------------------------------------------------------------------- #
def pil_to_b64(img: Image.Image, size: int | None = None, smooth: bool = True) -> str:
    if size:
        img = img.resize((size, size), Image.BICUBIC if smooth else Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def load_history() -> list[dict]:
    try:
        if HISTORY_FILE.exists():
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data[:MAX_HISTORY]
    except Exception:
        pass
    return []


def save_history(items: list[dict]) -> None:
    try:
        ASSETS_DIR.mkdir(exist_ok=True)
        HISTORY_FILE.write_text(json.dumps(items[:MAX_HISTORY]), encoding="utf-8")
    except Exception:
        pass


def time_ago(ts: float, now: float | None = None) -> str:
    secs = max(0, int((now or time.time()) - ts))
    if secs < 60:
        return "just now"
    if secs < 3600:
        return f"{secs // 60} min ago"
    if secs < 86400:
        return f"{secs // 3600} hr ago"
    return f"{secs // 86400} day ago"
