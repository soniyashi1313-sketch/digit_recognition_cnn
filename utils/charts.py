"""Plotly figures - dark theme, dashboard cards ke saath match karte hue."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

TEXT = "#cbd5e1"
GRID = "rgba(148,163,184,0.15)"


def _base(fig: go.Figure, title: str, height: int) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.04, y=0.96, font=dict(size=16, color="#f1f5f9")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT),
        height=height,
        margin=dict(l=50, r=20, t=55, b=45),
        legend=dict(bgcolor="rgba(0,0,0,0)", x=0.55, y=0.4),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def _empty(fig: go.Figure, msg: str) -> go.Figure:
    fig.add_annotation(text=msg, showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper",
                       font=dict(size=13, color="#94a3b8"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def training_figure(history: dict | None, height: int = 310, key: str = "accuracy") -> go.Figure:
    fig = go.Figure()
    is_acc = key == "accuracy"
    title = "📈 Training Progress" if is_acc else "📉 Loss Curve"
    if not history or not history.get(key):
        _empty(fig, "Training history file nahi mili.<br>train_model.py me history.json save karo (README dekho).")
        return _base(fig, title, height)

    train = history[key]
    val = history.get("val_" + key)
    epochs = list(range(1, len(train) + 1))
    fig.add_trace(go.Scatter(x=epochs, y=train, name="Train " + ("Acc" if is_acc else "Loss"),
                             mode="lines", line=dict(color="#38bdf8", width=3)))
    if val:
        fig.add_trace(go.Scatter(x=list(range(1, len(val) + 1)), y=val,
                                 name="Val " + ("Acc" if is_acc else "Loss"),
                                 mode="lines", line=dict(color="#fb923c", width=3)))
    fig.update_xaxes(title="Epoch")
    fig.update_yaxes(title="Accuracy" if is_acc else "Loss")
    if is_acc:
        low = max(0.0, min(min(train), min(val or train)) - 0.02)
        fig.update_yaxes(range=[low, 1.0])
    return _base(fig, title, height)


def confusion_figure(cm, height: int = 310, annotate: bool = False) -> go.Figure:
    cm = np.asarray(cm)
    labels = [str(i) for i in range(10)]
    fig = go.Figure(go.Heatmap(
        z=cm, x=labels, y=labels, colorscale="Blues",
        text=cm if annotate else None, texttemplate="%{text}" if annotate else None,
        hovertemplate="True %{y} → Predicted %{x}: %{z}<extra></extra>",
        colorbar=dict(thickness=10, tickfont=dict(color=TEXT)),
    ))
    fig.update_xaxes(title="Predicted Label", type="category", showgrid=False)
    fig.update_yaxes(title="True Label", type="category", autorange="reversed", showgrid=False)
    return _base(fig, "🧩 Confusion Matrix", height)


def per_class_figure(metrics: dict, height: int = 340) -> go.Figure:
    labels = [str(i) for i in range(10)]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=metrics["precision"], name="Precision", marker_color="#8b5cf6"))
    fig.add_trace(go.Bar(x=labels, y=metrics["recall"], name="Recall", marker_color="#38bdf8"))
    fig.add_trace(go.Bar(x=labels, y=metrics["f1"], name="F1-score", marker_color="#34d399"))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="Digit")
    fig.update_yaxes(title="Score", range=[max(0.0, min(metrics["recall"] + metrics["precision"]) - 0.02), 1.0])
    out = _base(fig, "📊 Per-class Performance", height)
    out.update_layout(legend=dict(x=0.02, y=1.12, orientation="h", bgcolor="rgba(0,0,0,0)"))
    return out


def probability_figure(probs, height: int = 260) -> go.Figure:
    labels = [str(i) for i in range(10)]
    best = int(np.argmax(probs))
    colors = ["#34d399" if i == best else "#6366f1" for i in range(10)]
    fig = go.Figure(go.Bar(x=labels, y=[float(p) * 100 for p in probs], marker_color=colors,
                           hovertemplate="Digit %{x}: %{y:.2f}%<extra></extra>"))
    fig.update_xaxes(title="Digit")
    fig.update_yaxes(title="Probability (%)", range=[0, 100])
    return _base(fig, "🔍 Class Probabilities (last prediction)", height)
