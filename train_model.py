"""CNN train karo (MNIST) aur model + graphs save karo.

Chalane ka tarika (project folder ke andar, virtual environment active hone par):
    python train_model.py                 # default 15 epochs (early stopping ke saath)
    python train_model.py --epochs 5      # quick test
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # faltu TensorFlow warnings kam karo

import pandas as pd

from utils import ASSETS_DIR, HISTORY_CSV, MODEL_DIR, MODEL_PATH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a CNN on MNIST.")
    parser.add_argument("--epochs", type=int, default=15, help="max epochs (default 15)")
    parser.add_argument("--batch-size", type=int, default=128, help="batch size (default 128)")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    return parser.parse_args()


def build_cnn_model():
    """CNN architecture banao.

    Conv -> BatchNorm -> Conv -> MaxPool -> Dropout (x2 blocks)
    -> Flatten -> Dense -> Dropout -> Softmax(10)
    Augmentation layers sirf training mein active rehte hain.
    """
    from tensorflow import keras

    layers = keras.layers
    model = keras.Sequential(
        [
            layers.Input(shape=(28, 28, 1)),
            # --- data augmentation (sirf training ke time) ---
            layers.RandomRotation(0.08, fill_mode="constant", fill_value=0.0),
            layers.RandomTranslation(0.08, 0.08, fill_mode="constant", fill_value=0.0),
            layers.RandomZoom(0.1, fill_mode="constant", fill_value=0.0),
            # --- block 1 ---
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            # --- block 2 ---
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            # --- classifier ---
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(10, activation="softmax"),
        ],
        name="digit_cnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    args = parse_args()

    try:
        from tensorflow import keras
    except ImportError:
        print("[ERROR] TensorFlow install nahi hai.")
        print("Pehle chalao:  pip install -r requirements.txt")
        sys.exit(1)

    from evaluation.evaluate import run_evaluation
    from utils.preprocessing import load_mnist

    keras.utils.set_random_seed(args.seed)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Step 1/4: MNIST dataset load ho raha hai (pehli baar download hoga)...")
    (x_train, y_train), (x_test, y_test) = load_mnist()
    print(f"Train images: {x_train.shape} | Test images: {x_test.shape}")

    print("=" * 60)
    print("Step 2/4: CNN model ban raha hai...")
    model = build_cnn_model()
    model.summary()

    print("=" * 60)
    print(f"Step 3/4: Training shuru (max {args.epochs} epochs)...")
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=3, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
        ),
    ]
    start = time.time()
    history = model.fit(
        x_train, y_train,
        validation_split=0.1,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    minutes = (time.time() - start) / 60
    print(f"Training complete: {minutes:.1f} minute")

    history_df = pd.DataFrame(history.history)
    history_df.insert(0, "epoch", range(1, len(history_df) + 1))
    history_df.to_csv(HISTORY_CSV, index=False)

    print("=" * 60)
    print("Step 4/4: Test set par evaluation + graphs...")
    model.save(MODEL_PATH)
    print(f"Model save hua: {MODEL_PATH}")

    results = run_evaluation(
        model, x_test, y_test, history=history_df,
        extra={
            "epochs_trained": int(len(history_df)),
            "parameters": int(model.count_params()),
            "training_minutes": round(minutes, 2),
        },
    )

    print("=" * 60)
    print(f"TEST ACCURACY : {results['accuracy'] * 100:.2f}%")
    print(f"TEST LOSS     : {results['loss']:.4f}")
    print("=" * 60)
    print(results["report_text"])
    print("Ab app chalao:  streamlit run app.py")


if __name__ == "__main__":
    main()
