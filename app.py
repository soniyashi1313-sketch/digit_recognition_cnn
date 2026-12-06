"""
Handwritten Digit Recognition Using CNN - Streamlit dashboard.
Existing trained model (model/*.keras ya *.h5) use hota hai; ML logic change nahi kiya gaya.
Run:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import io
import sys
import time
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import ui_components as ui  # noqa: E402
from utils import model_utils as mu  # noqa: E402

st.set_page_config(page_title="Digit Recognition App", page_icon="🧠", layout="wide")

PAGES = [
    ("Home", "🏠"),
    ("Model Performance", "📊"),
    ("Confusion Matrix", "🧩"),
    ("Prediction History", "🕘"),
    ("About", "ℹ️"),
]


# ----------------------------- helpers ------------------------------------- #
def show_plot(fig) -> None:
    """Streamlit versions ke beech compatible plotly display."""
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def html(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading CNN model...")
def get_model(path_str: str, mtime: float):
    return mu.load_cnn_model(Path(path_str))


@st.cache_resource(show_spinner="Model ko MNIST test set par evaluate kar raha hoon (pehli baar thoda time lagega)...")
def get_metrics(path_str: str, mtime: float):
    path = Path(path_str)
    return mu.load_or_compute_metrics(get_model(path_str, mtime), path)


def go_to(page: str) -> None:
    st.session_state.page = page


def clear_history() -> None:
    st.session_state.history = []
    st.session_state.last_result = None
    st.session_state.last_fid = None
    mu.save_history([])


# ----------------------------- state --------------------------------------- #
st.session_state.setdefault("page", "Home")
st.session_state.setdefault("history", mu.load_history())
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("last_fid", None)

css_path = ROOT / "assets" / "style.css"
if css_path.exists():
    html(f"<style>{css_path.read_text(encoding='utf-8')}</style>")

# ----------------------------- model --------------------------------------- #
model_path = mu.find_model_path()
model, metrics, model_error = None, None, None
if model_path is not None:
    try:
        mtime = model_path.stat().st_mtime
        model = get_model(str(model_path), mtime)
        metrics = get_metrics(str(model_path), mtime)
    except Exception as exc:  # model load / MNIST download problem
        model_error = str(exc)
history_data = mu.load_training_history()
accuracy = metrics["accuracy"] if metrics else None

# ----------------------------- sidebar ------------------------------------- #
with st.sidebar:
    html(ui.sidebar_brand())
    for name, icon in PAGES:
        st.button(f"{icon}  {name}", key=f"nav_{name}", on_click=go_to, args=(name,),
                  type="primary" if st.session_state.page == name else "secondary")
    html(ui.sidebar_about())

page = st.session_state.page


def render_status_messages() -> None:
    if model_path is None:
        st.error("Trained model nahi mila. Pehle `python train_model.py` chalao taaki model/ folder me "
                 ".keras ya .h5 file ban jaye.")
    elif model_error:
        st.error(f"Model / metrics load nahi ho paaye: {model_error}")


def render_footer(with_clear: bool = False) -> None:
    left, right = st.columns([5, 1])
    with left:
        html(ui.footer())
    if with_clear:
        with right:
            st.button("🗑️ Clear History", on_click=clear_history, key=f"clear_{page}")


# ----------------------------- pages --------------------------------------- #
def page_home() -> None:
    html(ui.page_header(model is not None))
    render_status_messages()

    col_up, col_res = st.columns([1.35, 1], gap="medium")
    with col_up:
        html(ui.upload_header())
        file = st.file_uploader("Upload digit image", type=["jpg", "jpeg", "png"],
                                label_visibility="collapsed", key="uploader")
        if file is not None and model is not None:
            data = file.getvalue()
            fid = hashlib.md5(data).hexdigest()
            if st.session_state.last_fid != fid:
                try:
                    img = Image.open(io.BytesIO(data))
                    arr, preview = mu.preprocess_image(img)
                    probs = mu.predict_digit(model, arr)
                    digit = int(probs.argmax())
                    conf = float(probs[digit]) * 100
                    st.session_state.last_result = {
                        "digit": digit, "confidence": conf, "probs": [float(p) for p in probs],
                        "preview_b64": mu.pil_to_b64(preview, 220),
                    }
                    st.session_state.history.insert(0, {
                        "digit": digit, "confidence": conf,
                        "thumb": mu.pil_to_b64(preview, 56), "ts": time.time(),
                    })
                    st.session_state.history = st.session_state.history[: mu.MAX_HISTORY]
                    mu.save_history(st.session_state.history)
                    st.session_state.last_fid = fid
                except Exception as exc:
                    st.error(f"Image process nahi ho payi: {exc}")
    with col_res:
        html(ui.result_card(st.session_state.last_result))

    html(ui.stat_cards(accuracy, model is not None))

    from utils import charts  # lazy: sirf jab plotly chahiye

    c1, c2, c3 = st.columns([1.15, 1.1, 1], gap="medium")
    with c1:
        show_plot(charts.training_figure(history_data))
    with c2:
        if metrics:
            show_plot(charts.confusion_figure(metrics["confusion_matrix"]))
        else:
            show_plot(charts.confusion_figure([[0] * 10] * 10))
    with c3:
        html(ui.history_card(st.session_state.history))
    render_footer(with_clear=True)


def page_performance() -> None:
    from utils import charts
    import pandas as pd

    html(ui.section_title("📊 Model Performance", "Real results on the 10,000-image MNIST test set"))
    render_status_messages()
    html(ui.stat_cards(accuracy, model is not None))
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        show_plot(charts.training_figure(history_data, 340))
    with c2:
        if history_data and history_data.get("loss"):
            show_plot(charts.training_figure(history_data, 340, key="loss"))
        elif metrics:
            show_plot(charts.per_class_figure(metrics, 340))
    if metrics:
        if history_data and history_data.get("loss"):
            show_plot(charts.per_class_figure(metrics))
        df = pd.DataFrame({
            "Digit": list(range(10)),
            "Precision": [round(v, 4) for v in metrics["precision"]],
            "Recall": [round(v, 4) for v in metrics["recall"]],
            "F1-score": [round(v, 4) for v in metrics["f1"]],
            "Test samples": metrics["support"],
        })
        st.dataframe(df, hide_index=True)
    last = st.session_state.last_result
    if last:
        show_plot(charts.probability_figure(last["probs"]))
    render_footer()


def page_confusion() -> None:
    from utils import charts

    html(ui.section_title("🧩 Confusion Matrix", "Rows = true digit, columns = predicted digit"))
    render_status_messages()
    if not metrics:
        st.info("Metrics available nahi hain - model load hone ke baad yahan matrix dikhega.")
    else:
        show_plot(charts.confusion_figure(metrics["confusion_matrix"], height=640, annotate=True))
        cm = metrics["confusion_matrix"]
        errors = sorted(((cm[i][j], i, j) for i in range(10) for j in range(10) if i != j), reverse=True)[:5]
        body = "<br>".join(f"True <b>{i}</b> → predicted <b>{j}</b>: {n} times" for n, i, j in errors)
        html(ui.info_panel("Most common mistakes", body))
    render_footer()


def page_history() -> None:
    html(ui.section_title("🕘 Prediction History", "Aapki saari pichhli predictions"))
    items = st.session_state.history
    if items:
        avg = sum(float(i["confidence"]) for i in items) / len(items)
        html(ui.info_panel("Summary", f"Total predictions: <b>{len(items)}</b> &nbsp;|&nbsp; "
                                       f"Average confidence: <b>{avg:.2f}%</b>"))
    html(ui.history_table(items))
    render_footer(with_clear=True)


def page_about() -> None:
    html(ui.section_title("ℹ️ About", "Handwritten Digit Recognition Using CNN"))
    html(ui.info_panel("Project", "Ek Convolutional Neural Network (CNN) jo MNIST dataset par train hua hai "
                                  "aur handwritten digits (0–9) ko pehchanta hai."))
    html(ui.info_panel("Tech stack", "Python • TensorFlow/Keras • NumPy • Pillow • Plotly • Streamlit • Scikit-learn"))
    html(ui.info_panel("Prediction kaise hoti hai?",
                       "1. Image upload → grayscale<br>2. Background auto-detect (white paper ho to invert)<br>"
                       "3. Digit crop → 20×20 → 28×28 par center (MNIST style)<br>"
                       "4. CNN probabilities nikalta hai → sabse high class = predicted digit"))
    if model is not None:
        with st.expander("Model architecture"):
            st.code(mu.model_summary_text(model))
    render_footer()


{
    "Home": page_home,
    "Model Performance": page_performance,
    "Confusion Matrix": page_confusion,
    "Prediction History": page_history,
    "About": page_about,
}[page]()
