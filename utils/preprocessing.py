"""Data loading and image preprocessing helpers.

Is file mein TensorFlow sirf ``load_mnist`` ke andar import hota hai, taaki
image preprocessing bina TensorFlow ke bhi test ho sake.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple, Union

import numpy as np
from PIL import Image, ImageOps

from utils import IMG_SIZE

InvertOption = Union[str, bool]


# ----------------------------------------------------------------------
# MNIST dataset
# ----------------------------------------------------------------------
def load_mnist() -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """MNIST download/load karo aur 0-1 range mein normalize karo.

    Returns:
        (x_train, y_train), (x_test, y_test)
        x shape = (N, 28, 28, 1), float32; y shape = (N,), integer labels.
    """
    from tensorflow import keras  # lazy import

    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = np.expand_dims(x_train.astype("float32") / 255.0, axis=-1)
    x_test = np.expand_dims(x_test.astype("float32") / 255.0, axis=-1)
    return (x_train, y_train.astype("int64")), (x_test, y_test.astype("int64"))


# ----------------------------------------------------------------------
# Image preprocessing (user upload -> MNIST style 28x28)
# ----------------------------------------------------------------------
def _to_grayscale(image: Image.Image) -> Image.Image:
    """Image ko grayscale mein convert karo (transparent PNG ko white par rakho)."""
    image = ImageOps.exif_transpose(image)
    has_alpha = image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    )
    if has_alpha:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, rgba)
    return image.convert("L")


def _needs_inversion(gray: np.ndarray) -> bool:
    """Agar background light hai (white paper) to True; MNIST ko black background chahiye."""
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    return bool(np.median(border) > 127)


def preprocess_image(
    image: Image.Image, invert: InvertOption = "auto"
) -> Tuple[np.ndarray, np.ndarray]:
    """Kisi bhi uploaded image ko MNIST format (1, 28, 28, 1) mein badlo.

    Steps (MNIST jaisa hi):
      1. Grayscale
      2. Auto-invert (white background -> black background, white digit)
      3. Noise/background saaf karo
      4. Digit ka bounding box crop karo
      5. Longest side ko 20 pixel par resize karo (aspect ratio same)
      6. 28x28 canvas mein center of mass ke hisaab se rakho

    Args:
        image: PIL image.
        invert: "auto", True ya False.

    Returns:
        (model_input, display_image)
        model_input: float32 array, shape (1, 28, 28, 1), values 0-1
        display_image: uint8 array, shape (28, 28)

    Raises:
        ValueError: agar image blank hai (koi digit nahi mila).
    """
    gray = np.asarray(_to_grayscale(image), dtype=np.float32)

    do_invert = _needs_inversion(gray) if invert == "auto" else bool(invert)
    if do_invert:
        gray = 255.0 - gray

    gray = gray - gray.min()
    peak = float(gray.max())
    if peak < 1.0:
        raise ValueError("Image blank lag rahi hai - isme koi digit nahi mila.")
    gray = gray / peak * 255.0
    gray[gray < 0.2 * 255.0] = 0.0  # halka noise / shadow hatao

    rows = np.where(gray.max(axis=1) > 0)[0]
    cols = np.where(gray.max(axis=0) > 0)[0]
    digit = gray[rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1]

    height, width = digit.shape
    scale = 20.0 / max(height, width)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    digit_img = Image.fromarray(digit.astype(np.uint8)).resize(
        (new_w, new_h), Image.Resampling.LANCZOS
    )
    digit = np.asarray(digit_img, dtype=np.float32)

    total = float(digit.sum())
    if total <= 0:
        raise ValueError("Digit resize ke baad gayab ho gaya - clear image try karo.")
    ys, xs = np.indices(digit.shape)
    center_y = float((ys * digit).sum() / total)
    center_x = float((xs * digit).sum() / total)

    top = int(round(IMG_SIZE / 2 - center_y))
    left = int(round(IMG_SIZE / 2 - center_x))
    top = min(max(top, 0), IMG_SIZE - new_h)
    left = min(max(left, 0), IMG_SIZE - new_w)

    canvas = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    canvas[top: top + new_h, left: left + new_w] = digit

    display = np.clip(canvas, 0, 255).astype(np.uint8)
    model_input = (canvas / 255.0).astype("float32").reshape(1, IMG_SIZE, IMG_SIZE, 1)
    return model_input, display


def predict_digit(
    model: Any, image: Image.Image, invert: InvertOption = "auto"
) -> Dict[str, Any]:
    """Image se digit predict karo.

    Returns dict with keys: digit, confidence (percent), probabilities (len 10),
    processed (28x28 uint8 image).
    """
    model_input, display = preprocess_image(image, invert)
    probabilities = np.asarray(model.predict(model_input, verbose=0))[0]
    digit = int(np.argmax(probabilities))
    return {
        "digit": digit,
        "confidence": float(probabilities[digit] * 100.0),
        "probabilities": probabilities,
        "processed": display,
    }
