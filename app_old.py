"""Handwritten Digit Recognition - Streamlit Dashboard.

Chalane ke liye:
    streamlit run app.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import (  # noqa: E402
    CONFUSION_PNG,
    CURVES_PNG,
    HISTORY_CSV,
    METRICS_JSON,
    MISCLASSIFIED_PNG,
    MODEL_PATH,
)
from utils.preprocessing import predict_digit  # noqa: E402

st.set_page_config(page_title="Digit Recognition CNN", page_icon="🔢", layout="wide")

PAGES = [
    "🏠 Home",
    "🔍 Predict Digit",
    "📜 Prediction History",
    "📊 Model Performance",
    "ℹ️ About",
]

CUSTOM_CSS = """
<style>
.hero {
    background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 55%, #db2777 100%);
    padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;
}
.hero h1 { margin: 0; font-size: 2rem; color: #ffffff; }
.hero p  { margin: .35rem 0 0 0; color: #ffffff; opacity: .92; }
.card {
    border: 1px solid rgba(128,128,128,.28); border-radius: 14px;
    padding: 1rem 1.2rem; background: rgba(128,128,128,.07); height: 100%;
}
.card h4 { margin-top: 0; }
.digit-box {
    text-align: center; padding: 1.1rem; border-radius: 16px;
    background: linear-gradient(135deg, #4f46e5, #7c3aed); color: #ffffff;
}
.digit-box .digit { font-size: 6rem; font-weight: 800; line-height: 1; color: #ffffff; }
.digit-box .label { font-size: .85rem; opacity: .9; letter-spacing: .12em; text-transform: uppercase; }
.digit-box .conf  { font-size: 1.5rem; font-weight: 700; margin-top: .4rem; color: #ffffff; }
</style>
"""


# ----------------------------------------------------------------------
# State / helpers
# ----------------------------------------------------------------------
def init_state() -> None:
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("uploader_key", 0)
    st.session_state.setdefault("last_signature", None)


def reset_app() -> None:
    """History saaf karo aur uploader ko naya bana do."""
    st.session_state["history"] = []
    st.session_state["last_signature"] = None
    st.session_state["uploader_key"] += 1


@st.cache_resource(show_spinner="Model load ho raha hai...")
def _load_cached_model(path_str: str, modified_time: float):
    from tensorflow import keras  # lazy import

    return keras.models.load_model(path_str)


def get_model() -> Tuple[Optional[Any], Optional[str]]:
    """(model, error_message) return karta hai. Failure cache nahi hota."""
    if not MODEL_PATH.exists():
        return None, "missing"
    try:
        model = _load_cached_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
        return model, None
    except ImportError:
        return None, "tensorflow"
    except Exception as exc:  # noqa: BLE001
        return None, f"Model load error: {exc}"


def load_metrics() -> Optional[Dict[str, Any]]:
    if not METRICS_JSON.exists():
        return None
    try:
        with open(METRICS_JSON, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def load_history_df() -> Optional[pd.DataFrame]:
    if not HISTORY_CSV.exists():
        return None
    try:
        return pd.read_csv(HISTORY_CSV)
    except (OSError, pd.errors.ParserError):
        return None


def show_model_problem(error: str) -> None:
    if error == "missing":
        st.error("Trained model abhi nahi mila.")
        st.markdown(
            "Pehle model train karo. VS Code ke terminal mein ye command chalao:\n\n"
            "```powershell\npython train_model.py\n```\n"
            "Training ke baad is page ko refresh (F5) karo."
        )
    elif error == "tensorflow":
        st.error("TensorFlow install nahi hai.")
        st.code("pip install -r requirements.txt", language="powershell")
    else:
        st.error(error)
        st.info("Model dobara train karo: `python train_model.py`")


# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
def render_sidebar() -> str:
    with st.sidebar:
        st.markdown("## 🔢 Digit Recognizer")
        st.caption("CNN + MNIST + Streamlit")
        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.divider()

        model, error = get_model()
        if model is not None:
            st.success("Model ready ✅")
        elif error == "missing":
            st.warning("Model nahi mila - pehle train karo")
        else:
            st.error("Model load nahi hua")

        st.metric("Predictions (is session mein)", len(st.session_state["history"]))
        if st.button("🔄 Reset everything"):
            reset_app()
            st.rerun()
        st.caption("Reset se history aur uploaded image dono saaf ho jaate hain.")
    return page


# ----------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------
def page_home() -> None:
    st.markdown(
        '<div class="hero"><h1>🔢 Handwritten Digit Recognition</h1>'
        "<p>Convolutional Neural Network se 0-9 ke handwritten digits pehchano - "
        "confidence percentage ke saath.</p></div>",
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    col1.markdown(
        '<div class="card"><h4>1️⃣ Upload</h4>Digit ki image upload karo '
        "(PNG / JPG). White paper par black pen wali photo bhi chalegi.</div>",
        unsafe_allow_html=True,
    )
    col2.markdown(
        '<div class="card"><h4>2️⃣ Predict</h4>Image ko MNIST style (28x28) mein badal kar '
        "CNN prediction deta hai.</div>",
        unsafe_allow_html=True,
    )
    col3.markdown(
        '<div class="card"><h4>3️⃣ Analyse</h4>Confidence, history aur model ki accuracy / '
        "confusion matrix dekho.</div>",
        unsafe_allow_html=True,
    )

    metrics = load_metrics()
    st.markdown("### Model Snapshot")
    if metrics:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test Accuracy", f"{metrics['test_accuracy'] * 100:.2f}%")
        m2.metric("Test Loss", f"{metrics['test_loss']:.4f}")
        m3.metric("Macro F1", f"{metrics.get('macro_f1', 0):.4f}")
        if "parameters" in metrics:
            m4.metric("Parameters", f"{metrics['parameters']:,}")
    else:
        st.info("Abhi metrics nahi hain. Model train karne ke baad yahan accuracy dikhegi.")

    with st.expander("CNN architecture (short)"):
        st.markdown(
            "- **Input:** 28 x 28 grayscale image\n"
            "- **Conv Block 1:** Conv(32) -> BatchNorm -> Conv(32) -> MaxPool -> Dropout\n"
            "- **Conv Block 2:** Conv(64) -> BatchNorm -> Conv(64) -> MaxPool -> Dropout\n"
            "- **Classifier:** Flatten -> Dense(128) -> Dropout(0.5) -> Dense(10, softmax)\n"
            "- **Optimizer:** Adam, **Loss:** sparse categorical crossentropy"
        )


def _invert_option(label: str):
    if label.startswith("Auto"):
        return "auto"
    if label.startswith("White"):
        return True
    return False


def page_predict() -> None:
    st.markdown("## 🔍 Predict Digit")
    model, error = get_model()
    if model is None:
        show_model_problem(error or "missing")
        return

    left, right = st.columns([1, 1.4])
    with left:
        mode_label = st.radio(
            "Image ka background kaisa hai?",
            [
                "Auto detect (recommended)",
                "White background, black digit",
                "Black background, white digit",
            ],
        )
        uploaded = st.file_uploader(
            "Digit ki image upload karo",
            type=["png", "jpg", "jpeg", "bmp", "webp"],
            key=f"uploader_{st.session_state['uploader_key']}",
        )
        st.caption("Tip: ek image mein sirf ek digit, mota stroke, saaf background.")

    if uploaded is None:
        with right:
            st.info("Left side se image upload karo. Prediction yahan dikhegi.")
        return

    invert = _invert_option(mode_label)
    try:
        image = Image.open(uploaded)
        image.load()
        result = predict_digit(model, image, invert=invert)
    except ValueError as exc:
        with right:
            st.error(str(exc))
        return
    except Exception as exc:  # noqa: BLE001
        with right:
            st.error(f"Prediction fail hui: {exc}")
        return

    confidence = result["confidence"]
    signature = (uploaded.name, uploaded.size, str(invert))
    if st.session_state["last_signature"] != signature:
        st.session_state["last_signature"] = signature
        st.session_state["history"].append(
            {
                "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "File": uploaded.name,
                "Prediction": result["digit"],
                "Confidence (%)": round(confidence, 2),
            }
        )

    with right:
        c1, c2, c3 = st.columns([1, 1, 1.2])
        c1.markdown("**Original**")
        c1.image(image, width=170)
        processed = Image.fromarray(result["processed"]).resize(
            (170, 170), Image.Resampling.NEAREST
        )
        c2.markdown("**Model ne ye dekha (28x28)**")
        c2.image(processed, width=170)
        c3.markdown(
            f'<div class="digit-box"><div class="label">Predicted Digit</div>'
            f'<div class="digit">{result["digit"]}</div>'
            f'<div class="conf">{confidence:.2f}% confident</div></div>',
            unsafe_allow_html=True,
        )

        st.progress(float(min(max(confidence / 100.0, 0.0), 1.0)))
        if confidence < 70:
            st.warning(
                "Confidence kam hai. Zyada clear image, mota stroke ya "
                "background option badal kar try karo."
            )
        else:
            st.success("Prediction reliable lag rahi hai.")

    st.markdown("### Sabhi digits ki probability")
    probs = np.asarray(result["probabilities"]) * 100.0
    prob_df = pd.DataFrame({"Probability (%)": probs}, index=[str(i) for i in range(10)])
    chart_col, table_col = st.columns([2, 1])
    chart_col.bar_chart(prob_df)
    top3 = (
        prob_df.reset_index()
        .rename(columns={"index": "Digit"})
        .sort_values("Probability (%)", ascending=False)
        .head(3)
        .reset_index(drop=True)
    )
    top3["Probability (%)"] = top3["Probability (%)"].round(2)
    table_col.markdown("**Top 3 guesses**")
    table_col.dataframe(top3, hide_index=True)


def page_history() -> None:
    st.markdown("## 📜 Prediction History")
    history = st.session_state["history"]
    if not history:
        st.info("Abhi koi prediction nahi hui. 'Predict Digit' page par image upload karo.")
        return

    df = pd.DataFrame(history)
    m1, m2, m3 = st.columns(3)
    m1.metric("Total predictions", len(df))
    m2.metric("Average confidence", f"{df['Confidence (%)'].mean():.2f}%")
    m3.metric("Most frequent digit", int(df["Prediction"].mode().iloc[0]))

    st.dataframe(df, hide_index=True)

    chart1, chart2 = st.columns(2)
    counts = df["Prediction"].value_counts().reindex(range(10), fill_value=0).sort_index()
    count_df = pd.DataFrame({"Count": counts.values}, index=[str(i) for i in range(10)])
    chart1.markdown("**Kaunsa digit kitni baar predict hua**")
    chart1.bar_chart(count_df)
    chart2.markdown("**Confidence trend (%)**")
    chart2.line_chart(df[["Confidence (%)"]])

    b1, b2 = st.columns(2)
    b1.download_button(
        "⬇️ History CSV download karo",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="prediction_history.csv",
        mime="text/csv",
    )
    if b2.button("🗑️ Sirf history clear karo"):
        st.session_state["history"] = []
        st.session_state["last_signature"] = None
        st.rerun()


def page_performance() -> None:
    st.markdown("## 📊 Model Performance")
    metrics = load_metrics()
    history = load_history_df()

    if not metrics and history is None:
        st.info("Abhi training results nahi hain. Pehle `python train_model.py` chalao.")
        return

    if metrics:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test Accuracy", f"{metrics['test_accuracy'] * 100:.2f}%")
        m2.metric("Test Loss", f"{metrics['test_loss']:.4f}")
        m3.metric("Epochs trained", metrics.get("epochs_trained", "-"))
        params = metrics.get("parameters")
        m4.metric("Parameters", f"{params:,}" if params else "-")
        st.caption(f"Last evaluated: {metrics.get('evaluated_at', 'n/a')}")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📈 Accuracy & Loss", "🧩 Confusion Matrix", "📋 Per-digit report", "❌ Galat predictions"]
    )

    with tab1:
        if history is not None and "epoch" in history.columns:
            indexed = history.set_index("epoch")
            acc_cols = [c for c in ("accuracy", "val_accuracy") if c in indexed.columns]
            loss_cols = [c for c in ("loss", "val_loss") if c in indexed.columns]
            c1, c2 = st.columns(2)
            c1.markdown("**Accuracy**")
            c1.line_chart(indexed[acc_cols])
            c2.markdown("**Loss**")
            c2.line_chart(indexed[loss_cols])
        if CURVES_PNG.exists():
            st.image(str(CURVES_PNG), caption="Training curves (matplotlib)", width=900)
        if history is None and not CURVES_PNG.exists():
            st.info("Training history file nahi mili.")

    with tab2:
        if CONFUSION_PNG.exists():
            st.image(str(CONFUSION_PNG), caption="Confusion matrix - MNIST test set", width=620)
        else:
            st.info("Confusion matrix image nahi mili.")

    with tab3:
        if metrics and "per_class" in metrics:
            rows = []
            for digit, values in metrics["per_class"].items():
                rows.append(
                    {
                        "Digit": digit,
                        "Precision": round(values["precision"], 4),
                        "Recall": round(values["recall"], 4),
                        "F1-score": round(values["f1_score"], 4),
                        "Samples": int(values["support"]),
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True)
        else:
            st.info("Per-digit report available nahi hai.")

    with tab4:
        if MISCLASSIFIED_PNG.exists():
            st.image(str(MISCLASSIFIED_PNG), caption="Model ne ye digits galat pehchane", width=900)
        else:
            st.info("Koi misclassified image file nahi mili.")


def page_about() -> None:
    st.markdown("## ℹ️ About This Project")
    st.markdown(
        """
**Handwritten Digit Recognition Using CNN** - ek college-level deep learning project.

**Technologies:** Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, Scikit-learn, Pillow, Streamlit

**Dataset:** MNIST - 60,000 training aur 10,000 test images (28x28 grayscale).

**Upload ki hui image par kya hota hai?**
1. Grayscale mein convert
2. White background ho to automatically invert (MNIST = black background)
3. Noise hatana aur digit ko crop karna
4. Longest side 20 pixel, phir 28x28 canvas ke center mein rakhna
5. CNN se 10 probabilities -> sabse zyada wala digit = prediction

**Better result ke liye tips:**
- Ek image mein ek hi digit
- Mota, dark stroke (marker / thick pen)
- Saaf background, kam shadow
"""
    )


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_state()
    page = render_sidebar()

    if page == PAGES[0]:
        page_home()
    elif page == PAGES[1]:
        page_predict()
    elif page == PAGES[2]:
        page_history()
    elif page == PAGES[3]:
        page_performance()
    else:
        page_about()


main()
