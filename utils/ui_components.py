"""Pure-HTML building blocks for the dashboard (koi streamlit import nahi)."""
from __future__ import annotations

from html import escape

from utils.model_utils import time_ago


def compact(s: str) -> str:
    """Markdown ko HTML ko 'code block' samajhne se rokta hai (indent hata deta hai)."""
    return "".join(line.strip() for line in s.splitlines())


BRAIN_SVG = compact("""
<svg viewBox="0 0 120 120" width="112" height="112" xmlns="http://www.w3.org/2000/svg">
<defs>
<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
<stop offset="0" stop-color="#c4b5fd"/><stop offset="0.5" stop-color="#8b5cf6"/><stop offset="1" stop-color="#38bdf8"/>
</linearGradient>
<filter id="glow" x="-40%" y="-40%" width="180%" height="180%">
<feGaussianBlur stdDeviation="3" result="b"/>
<feMerge><feMergeNode in="b"/><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
</filter>
</defs>
<g fill="none" stroke="url(#bg)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" filter="url(#glow)">
<path d="M60 18 C50 10 34 12 30 26 C18 28 12 40 18 50 C10 58 14 74 26 76 C28 90 44 100 60 96"/>
<path d="M60 18 C70 10 86 12 90 26 C102 28 108 40 102 50 C110 58 106 74 94 76 C92 90 76 100 60 96"/>
<path d="M60 18 V96"/>
<path d="M30 26 C40 30 44 38 40 46"/><path d="M18 50 C28 50 36 56 34 64"/><path d="M26 76 C36 72 46 76 48 86"/>
<path d="M90 26 C80 30 76 38 80 46"/><path d="M102 50 C92 50 84 56 86 64"/><path d="M94 76 C84 72 74 76 72 86"/>
</g>
<g fill="#67e8f9" filter="url(#glow)">
<circle cx="40" cy="46" r="3"/><circle cx="34" cy="64" r="3"/><circle cx="48" cy="86" r="3"/>
<circle cx="80" cy="46" r="3"/><circle cx="86" cy="64" r="3"/><circle cx="72" cy="86" r="3"/><circle cx="60" cy="56" r="3"/>
</g>
</svg>
""")


def sidebar_brand() -> str:
    return compact(f"""
    <div class="brand">
      <div class="brand-logo">{BRAIN_SVG}</div>
      <div class="brand-title">Digit Recognition</div>
      <div class="brand-sub">CNN Project</div>
      <div class="brand-tag">Predict • Analyze • Learn</div>
    </div>
    """)


def sidebar_about() -> str:
    return compact("""
    <div class="side-about">
      <div class="side-about-title">🎓 About This Project</div>
      <div class="side-about-text">Handwritten Digit Recognition using CNN with MNIST Dataset</div>
      <div class="side-about-foot">❤️ Built with Streamlit</div>
    </div>
    """)


def page_header(model_ready: bool) -> str:
    badge = ("<span class='dot ok'></span>CNN Model: Ready" if model_ready
             else "<span class='dot bad'></span>CNN Model: Not Found")
    return compact(f"""
    <div class="header-row">
      <div>
        <div class="page-title">✨ Handwritten Digit <span class="grad">Recognition</span></div>
        <div class="page-sub">Upload a handwritten digit image and let AI predict it!</div>
        <div class="title-underline"></div>
      </div>
      <div class="model-badge">{badge}</div>
    </div>
    """)


def section_title(text: str, sub: str = "") -> str:
    sub_html = f"<div class='page-sub'>{escape(sub)}</div>" if sub else ""
    return compact(f"<div class='page-title small'>{text}</div>{sub_html}<div class='title-underline'></div>")


def upload_header() -> str:
    return compact("""
    <div class="upload-head">
      <div class="upload-icon">☁️</div>
      <div class="upload-title">Upload an image of a handwritten digit</div>
      <div class="upload-sub">(JPG, PNG files)</div>
    </div>
    """)


def result_card(result: dict | None) -> str:
    if not result:
        return compact("""
        <div class="result-card empty">
          <div class="result-head"><span class="check pending">…</span>Prediction Result</div>
          <div class="empty-text">Koi image upload karo —<br>prediction yahan dikhega.</div>
        </div>
        """)
    conf = max(0.0, min(100.0, float(result["confidence"])))
    return compact(f"""
    <div class="result-card">
      <div class="result-head"><span class="check">✔</span>Prediction Result</div>
      <div class="result-body">
        <div class="digit-box"><img src="data:image/png;base64,{result['preview_b64']}" alt="processed digit"/></div>
        <div class="result-info">
          <div class="digit-line"><span class="g">Digit:</span> <span class="n">{int(result['digit'])}</span></div>
          <div class="conf-line">Confidence: <b>{conf:.2f}%</b></div>
          <div class="bar"><div class="bar-fill" style="width:{conf:.2f}%"></div></div>
        </div>
      </div>
    </div>
    """)


def stat_cards(accuracy: float | None, model_ok: bool) -> str:
    if accuracy is None:
        acc_html = "<div class='stat-value'>—</div>"
    else:
        pct = accuracy * 100
        tag = "Excellent!" if pct >= 98 else ("Good" if pct >= 95 else "Can improve")
        acc_html = f"<div class='stat-value'>{pct:.2f}% <span class='stat-tag'>↑ {tag}</span></div>"
    status = ("<span class='dot ok'></span>Model Loaded" if model_ok
              else "<span class='dot bad'></span>Model Not Found")
    tick = "<span class='tick'>✓</span>" if model_ok else ""
    return compact(f"""
    <div class="stat-grid">
      <div class="stat-card"><div class="stat-icon i-red">🎯</div>
        <div><div class="stat-label">Model Accuracy</div>{acc_html}</div></div>
      <div class="stat-card"><div class="stat-icon i-orange">🔢</div>
        <div><div class="stat-label">Total Classes</div><div class="stat-value">0 – 9</div></div></div>
      <div class="stat-card"><div class="stat-icon i-blue">🗄️</div>
        <div><div class="stat-label">Dataset</div><div class="stat-value">MNIST</div></div></div>
      <div class="stat-card"><div class="stat-icon i-green">✅</div>
        <div><div class="stat-label">Status</div><div class="stat-value small">{status}</div></div>{tick}</div>
    </div>
    """)


def history_rows(items: list[dict], limit: int | None = 5, now: float | None = None) -> str:
    shown = items[:limit] if limit else items
    if not shown:
        return "<div class='empty-text'>Abhi tak koi prediction nahi.</div>"
    rows = "".join(
        f"<div class='hist-row'><img src='data:image/png;base64,{escape(it['thumb'])}'/>"
        f"<span class='hist-conf'>{float(it['confidence']):.2f}%</span>"
        f"<span class='hist-time'>{escape(time_ago(float(it['ts']), now))}</span></div>"
        for it in shown
    )
    return rows


def history_card(items: list[dict], limit: int = 5) -> str:
    return compact(f"""
    <div class="panel history-panel">
      <div class="panel-title">🕘 Prediction History</div>
      {history_rows(items, limit)}
    </div>
    """)


def history_table(items: list[dict]) -> str:
    if not items:
        return "<div class='panel'><div class='empty-text'>Abhi tak koi prediction nahi. Home page par image upload karo.</div></div>"
    rows = "".join(
        f"<div class='hist-row wide'><img src='data:image/png;base64,{escape(it['thumb'])}'/>"
        f"<span class='hist-digit'>Digit {int(it['digit'])}</span>"
        f"<span class='hist-conf'>{float(it['confidence']):.2f}%</span>"
        f"<span class='hist-time'>{escape(time_ago(float(it['ts'])))}</span></div>"
        for it in items
    )
    return f"<div class='panel'>{rows}</div>"


def footer() -> str:
    return "<div class='footer'>Made with ❤️ using Streamlit | Handwritten Digit Recognition Project</div>"


def info_panel(title: str, body_html: str) -> str:
    return compact(f"<div class='panel'><div class='panel-title'>{title}</div><div class='panel-body'>{body_html}</div></div>")
