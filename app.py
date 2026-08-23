"""
KneeIQ — AI-Assisted Assessment of Medial Meniscus Thickness &
Patient-Specific Knee Implant Sizing.

Streamlit + LangChain reference implementation of all six hackathon
solutions, wired into one pipeline:

  Image -> Segmentation (S1/S2) -> Measurement -> OA Correlation (S3)
        -> Implant Matching (S4) -> AI Report (S5) -> Review & Sign-off (S6)

Run:  streamlit run app.py
"""
from __future__ import annotations

import datetime as dt

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from config import (
    APP_TITLE, APP_TAGLINE, NAVY, NAVY_2, TEAL, TEAL_DARK, BG, CARD, INK,
    MUTED, WARN, GOOD, BAD, AMBER, BORDER, TEXT_INK, FONT_DISPLAY, FONT_BODY,
    FONT_MONO, PIPELINE_STEPS, IMPLANT_DB, DISCLAIMER, LANGUAGES,
)
from modules import segmentation as seg_mod
from modules import measurement as meas_mod
from modules import correlation as corr_mod
from modules import implant_matching as implant_mod
from modules import report_generator as report_mod
from modules import visualization as viz_mod
from modules import recommendations as rec_mod
from modules import translate as translate_mod

# --------------------------------------------------------------------------
# PAGE CONFIG & GLOBAL STYLE
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="KneeIQ · AI Knee Assessment",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    :root {{
        --ink: {INK}; --navy: {NAVY}; --navy-2: {NAVY_2};
        --teal: {TEAL}; --teal-dark: {TEAL_DARK};
        --amber: {AMBER}; --bad: {BAD}; --good: {GOOD};
        --border: {BORDER}; --muted: {MUTED}; --text: {TEXT_INK};
    }}

    html, body, .stApp {{ background: {BG}; font-family: {FONT_BODY}; color: {TEXT_INK}; }}
    #MainMenu, header, footer {{ visibility: hidden; }}
    h1, h2, h3, h4 {{ font-family: {FONT_DISPLAY}; letter-spacing: -0.01em; }}

    /* respect reduced-motion preference */
    @media (prefers-reduced-motion: reduce) {{
        * {{ animation-duration: 0.001ms !important; transition-duration: 0.001ms !important; }}
    }}

    /* ---------------- HERO — imaging-console signature ---------------- */
    .hero {{
        position: relative;
        background:
            radial-gradient(1100px 420px at 8% -10%, rgba(31,203,182,0.16), transparent 60%),
            linear-gradient(120deg, {INK} 0%, {NAVY} 55%, {NAVY_2} 100%);
        border-radius: 20px;
        padding: 38px 44px;
        color: white;
        margin-bottom: 22px;
        overflow: hidden;
        border: 1px solid rgba(31,203,182,0.25);
    }}
    .hero::after {{
        content: "";
        position: absolute; left: 0; right: 0; top: 0; height: 2px;
        background: linear-gradient(90deg, transparent, {TEAL}, transparent);
        animation: scanline 4.5s ease-in-out infinite;
    }}
    @keyframes scanline {{
        0%   {{ transform: translateY(0); opacity: 0; }}
        8%   {{ opacity: 1; }}
        50%  {{ transform: translateY(220px); opacity: 0.7; }}
        92%  {{ opacity: 1; }}
        100% {{ transform: translateY(0); opacity: 0; }}
    }}
    .reticle {{ position: relative; }}
    .reticle::before, .reticle::after,
    .reticle .rt-tl, .reticle .rt-tr, .reticle .rt-bl, .reticle .rt-br {{ box-sizing: border-box; }}
    .reticle span.rt-corner {{
        position: absolute; width: 16px; height: 16px;
        border: 2px solid {TEAL}; opacity: 0.85; pointer-events: none;
        transition: width 0.25s ease, height 0.25s ease;
    }}
    .reticle .rt-tl {{ top: -1px; left: -1px; border-right: none; border-bottom: none; border-radius: 6px 0 0 0; }}
    .reticle .rt-tr {{ top: -1px; right: -1px; border-left: none; border-bottom: none; border-radius: 0 6px 0 0; }}
    .reticle .rt-bl {{ bottom: -1px; left: -1px; border-right: none; border-top: none; border-radius: 0 0 0 6px; }}
    .reticle .rt-br {{ bottom: -1px; right: -1px; border-left: none; border-top: none; border-radius: 0 0 6px 0; }}
    .reticle:hover span.rt-corner {{ width: 22px; height: 22px; }}

    .hero .eyebrow {{
        text-transform: uppercase; letter-spacing: 3px; font-size: 11.5px;
        color: {TEAL}; font-weight: 700; margin-bottom: 10px;
        font-family: {FONT_MONO};
    }}
    .hero h1 {{ font-size: 32px; font-weight: 700; margin: 0 0 10px 0; line-height: 1.22; }}
    .hero p {{ color: #C3D2E5; font-size: 15.5px; max-width: 700px; margin: 0; line-height: 1.55; }}

    /* ---------------- badges ---------------- */
    .badge {{
        display: inline-block; padding: 4px 11px; border-radius: 999px;
        font-size: 11px; font-weight: 700; margin-right: 6px; margin-bottom: 4px;
        letter-spacing: 0.02em; transition: transform 0.15s ease;
    }}
    .badge:hover {{ transform: translateY(-1px); }}
    .badge-teal {{ background: rgba(31,203,182,0.14); color: {TEAL_DARK}; border: 1px solid rgba(31,203,182,0.4); }}
    .badge-navy {{ background: rgba(15,37,68,0.07); color: {NAVY}; border: 1px solid rgba(15,37,68,0.18); }}
    .badge-warn {{ background: rgba(217,142,43,0.13); color: {AMBER}; border: 1px solid rgba(217,142,43,0.4); }}
    .badge-bad {{ background: rgba(217,80,58,0.11); color: {BAD}; border: 1px solid rgba(217,80,58,0.35); }}
    .badge-good {{ background: rgba(14,147,132,0.13); color: {GOOD}; border: 1px solid rgba(14,147,132,0.4); }}

    /* ---------------- cards ---------------- */
    .card {{
        background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px;
        padding: 20px 22px; margin-bottom: 14px;
        transition: box-shadow 0.2s ease, border-color 0.2s ease, transform 0.2s ease;
    }}
    .card:hover {{
        box-shadow: 0 10px 28px -12px rgba(15,37,68,0.22);
        border-color: rgba(31,203,182,0.45);
        transform: translateY(-2px);
    }}
    .card h4 {{ margin-top: 0; color: {NAVY}; font-weight: 700; }}
    .small-muted {{ color: {MUTED}; font-size: 13px; }}
    .mono {{ font-family: {FONT_MONO}; }}

    /* ---------------- pipeline nav (hover-interactive step strip) ---------------- */
    .pipeline-nav {{ display: flex; gap: 8px; margin: 4px 0 22px 0; flex-wrap: wrap; }}
    .step-pill {{
        display: flex; align-items: center; gap: 9px; padding: 9px 15px;
        background: white; border: 1px solid {BORDER}; border-radius: 999px;
        font-size: 12.5px; color: {MUTED}; font-weight: 600; flex: 1; min-width: 130px;
        cursor: default; transition: all 0.2s cubic-bezier(.2,.8,.2,1);
        position: relative;
    }}
    .step-pill:hover {{
        border-color: {TEAL}; color: {NAVY}; background: rgba(31,203,182,0.06);
        transform: translateY(-3px); box-shadow: 0 8px 18px -8px rgba(31,203,182,0.5);
    }}
    .step-pill .n {{
        background: {NAVY}; color: {TEAL}; width: 22px; height: 22px; border-radius: 50%;
        display: flex; align-items: center; justify-content: center; font-size: 11px;
        font-family: {FONT_MONO}; font-weight: 600; flex-shrink: 0;
        transition: background 0.2s ease, color 0.2s ease;
    }}
    .step-pill:hover .n {{ background: {TEAL}; color: {INK}; }}

    /* ---------------- metrics ---------------- */
    div[data-testid="stMetric"] {{
        background: white; border: 1px solid {BORDER}; border-radius: 12px; padding: 14px 16px;
        transition: box-shadow 0.2s ease, border-color 0.2s ease;
    }}
    div[data-testid="stMetric"]:hover {{ border-color: {TEAL}; box-shadow: 0 6px 16px -8px rgba(31,203,182,0.4); }}
    div[data-testid="stMetricValue"] {{ font-family: {FONT_MONO}; color: {NAVY}; font-weight: 600; }}

    /* ---------------- tabs ---------------- */
    .stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {BORDER}; }}
    .stTabs [data-baseweb="tab"] {{
        background: transparent; border-radius: 10px 10px 0 0; padding: 10px 18px;
        font-weight: 600; color: {MUTED}; transition: all 0.18s ease; position: relative;
    }}
    .stTabs [data-baseweb="tab"]:hover {{ background: rgba(31,203,182,0.08); color: {NAVY}; }}
    .stTabs [aria-selected="true"] {{ color: {NAVY} !important; background: white; }}
    .stTabs [aria-selected="true"]::after {{
        content: ""; position: absolute; left: 12px; right: 12px; bottom: -1px; height: 2px;
        background: {TEAL}; border-radius: 2px;
    }}

    /* ---------------- buttons ---------------- */
    .stButton > button {{
        border-radius: 10px; font-weight: 600; transition: all 0.18s ease;
        border: 1px solid {BORDER};
    }}
    .stButton > button:hover {{ transform: translateY(-1px); box-shadow: 0 8px 16px -8px rgba(15,37,68,0.35); }}
    .stButton > button[kind="primary"] {{
        background: linear-gradient(120deg, {NAVY}, {NAVY_2}); border: none;
    }}
    .stButton > button[kind="primary"]:hover {{
        background: linear-gradient(120deg, {NAVY_2}, {TEAL_DARK});
        box-shadow: 0 10px 22px -8px rgba(31,203,182,0.55);
    }}

    /* ---------------- sidebar ---------------- */
    section[data-testid="stSidebar"] {{
        background: {INK}; border-right: 1px solid rgba(31,203,182,0.15);
    }}
    /* All plain text on the dark sidebar -> light. !important because
       Streamlit's own theme CSS (from .streamlit/config.toml) sets text
       color with equal-or-higher specificity and would otherwise win,
       which is exactly what caused radio/checkbox labels to wash out. */
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] li,
    section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"],
    section[data-testid="stSidebar"] div[data-testid="stWidgetLabel"] {{
        color: #DCE6F2 !important;
    }}
    section[data-testid="stSidebar"] h3 {{
        color: {TEAL} !important; font-size: 13px; text-transform: uppercase; letter-spacing: 1.5px;
        font-family: {FONT_MONO}; font-weight: 600; margin-top: 18px;
    }}
    section[data-testid="stSidebar"] .stCaption,
    section[data-testid="stSidebar"] small {{ color: #7C93AD !important; }}

    /* Radio & checkbox selection indicators (the circle/box itself) */
    section[data-testid="stSidebar"] div[data-baseweb="radio"] div:first-child,
    section[data-testid="stSidebar"] div[role="radiogroup"] label div:first-child {{
        border-color: {TEAL} !important;
    }}

    /* widget VALUE text sits on its own light input/dropdown surface ->
       force dark text there, or it becomes invisible against that light
       background. Comes AFTER the light-text rule above and is more
       specific, so it correctly wins for just these elements. */
    section[data-testid="stSidebar"] div[data-baseweb="select"] *,
    section[data-testid="stSidebar"] div[data-baseweb="input"] input,
    section[data-testid="stSidebar"] div[data-baseweb="base-input"] input,
    section[data-testid="stSidebar"] input,
    section[data-testid="stSidebar"] textarea {{
        color: {TEXT_INK} !important;
    }}


    /* ---------------- image reticle frame (segmentation views) ---------------- */
    .img-frame {{ position: relative; border-radius: 12px; overflow: hidden; }}

    .footer-note {{ text-align: center; color: {MUTED}; font-size: 12px; margin-top: 30px; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def reticle_open() -> str:
    return (
        '<div class="reticle">'
        '<span class="rt-corner rt-tl"></span><span class="rt-corner rt-tr"></span>'
        '<span class="rt-corner rt-bl"></span><span class="rt-corner rt-br"></span>'
    )


def reticle_close() -> str:
    return "</div>"


def render_reticle_image(image_bgr: np.ndarray, caption: str = "") -> None:
    """Embed a BGR image as base64 inside a .reticle div so the corner
    brackets actually frame the image (st.image can't be nested inside
    HTML written via st.markdown, so we encode + embed it directly)."""
    import base64
    ok, buf = cv2.imencode(".png", image_bgr)
    b64 = base64.b64encode(buf).decode()
    cap_html = f'<div class="small-muted" style="margin-top:6px;">{caption}</div>' if caption else ""
    st.markdown(
        f'<div class="reticle img-frame">'
        f'<span class="rt-corner rt-tl"></span><span class="rt-corner rt-tr"></span>'
        f'<span class="rt-corner rt-bl"></span><span class="rt-corner rt-br"></span>'
        f'<img src="data:image/png;base64,{b64}" style="width:100%;display:block;border-radius:12px;">'
        f'</div>{cap_html}',
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------
# SESSION STATE DEFAULTS
# --------------------------------------------------------------------------
DEFAULTS = {
    "image": None,
    "image_source": None,
    "results": None,       # dict holding full pipeline output
    "overrides": {},        # clinician-adjusted values
    "audit_log": [],
    "signed_off": False,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# --------------------------------------------------------------------------
# HERO
# --------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero reticle">
        <span class="rt-corner rt-tl"></span><span class="rt-corner rt-tr"></span>
        <span class="rt-corner rt-bl"></span><span class="rt-corner rt-br"></span>
        <div class="eyebrow">MEDTECH · AI IN CLINICAL IMAGING · HACKATHON DEMO</div>
        <h1>{APP_TITLE}</h1>
        <p>{APP_TAGLINE} Six solutions, one pipeline — from raw knee image to a
        clinician-verified implant-sizing recommendation.</p>
        <div style="margin-top:18px;">
            <span class="badge badge-teal">Phase 1 · Solutions 1 + 3</span>
            <span class="badge badge-teal">Phase 2 · +Solution 2</span>
            <span class="badge badge-teal">Phase 3 · +Solutions 4–6</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

pills_html = '<div class="pipeline-nav">' + "".join(
    f'<div class="step-pill" title="{desc}"><span class="n">{i+1}</span>{name}</div>'
    for i, (name, desc) in enumerate(PIPELINE_STEPS)
) + "</div>"
st.markdown(pills_html, unsafe_allow_html=True)

# --------------------------------------------------------------------------
# SIDEBAR — patient context, calibration, engine & LLM configuration
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🧑‍⚕️ Patient context")
    age = st.slider("Age", 18, 90, 58)
    sex = st.selectbox("Sex", ["Female", "Male"])

    st.markdown("### 📏 Image calibration")
    pixel_spacing = st.number_input(
        "Pixel spacing (mm / pixel)", min_value=0.02, max_value=1.0, value=0.17, step=0.01,
        help="From the DICOM PixelSpacing tag in a real deployment. Default approximates a typical AP-knee radiograph at this demo's resolution.",
    )

    st.markdown("### 🧠 Segmentation engine")
    engine_choice = st.radio(
        "Solution 1 vs Solution 2",
        ["Classical CV (Solution 1)", "Deep-Learning-style (Solution 2)", "Compare both"],
        index=0,
    )

    st.markdown("### 🤖 AI reporting (Solution 5)")
    provider_label = st.selectbox("LLM provider", ["None (offline template)", "OpenAI", "Anthropic"])
    provider = {"None (offline template)": "none", "OpenAI": "openai", "Anthropic": "anthropic"}[provider_label]
    api_key = None
    model_name = None
    if provider != "none":
        api_key = st.text_input(f"{provider_label} API key", type="password")
        model_name = st.text_input(
            "Model name (optional)",
            value="gpt-4o-mini" if provider == "openai" else "claude-3-5-haiku-latest",
        )
        st.caption("Key stays in this browser session only. If the call fails for any reason, the app falls back to the offline template automatically.")

    st.markdown("### 🌐 Report language")
    report_language = st.selectbox("Language", list(LANGUAGES.keys()))
    if report_language != "English":
        st.caption("Report & diet tabs are machine-translated automatically (needs internet). Add an LLM key above for a higher-quality, natively-written report instead.")

    with st.expander("ℹ️ About this project"):
        st.markdown(
            "Knee OA is hard to assess consistently: manual meniscus measurement "
            "is subjective, slow, and doesn't standardize implant sizing. This "
            "demo automates detection → measurement → OA correlation → implant "
            "matching → clinician-facing reporting, with a human-in-the-loop "
            "verification step before anything is signed off."
        )
        st.caption(DISCLAIMER)

# --------------------------------------------------------------------------
# STEP 1 — IMAGE INPUT
# --------------------------------------------------------------------------
st.markdown("## Step 1 · Knee Image Input")
img_col1, img_col2 = st.columns([2, 1])

with img_col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### Get an image")
    uploaded = st.file_uploader("Upload X-ray / MRI slice (PNG/JPG)", type=["png", "jpg", "jpeg"])
    st.caption("No patient image handy? Generate a synthetic AP-knee radiograph-style demo image instead.")
    gen_col1, gen_col2 = st.columns(2)
    with gen_col1:
        if st.button("🎲 Generate demo image", use_container_width=True):
            st.session_state.image = seg_mod.make_synthetic_knee_image(seed=int(np.random.randint(0, 100000)))
            st.session_state.image_source = "Synthetic demo image"
            st.session_state.results = None
    with gen_col2:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.image = None
            st.session_state.results = None
    st.markdown("</div>", unsafe_allow_html=True)

if uploaded is not None:
    file_bytes = np.frombuffer(uploaded.read(), np.uint8)
    decoded = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if decoded is not None:
        st.session_state.image = decoded
        st.session_state.image_source = f"Uploaded: {uploaded.name}"
        st.session_state.results = None

with img_col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    if st.session_state.image is not None:
        render_reticle_image(st.session_state.image, caption=st.session_state.image_source)
    else:
        st.info("Upload a knee image or generate a synthetic demo image to begin.")
    st.markdown("</div>", unsafe_allow_html=True)

run_disabled = st.session_state.image is None
run_clicked = st.button("▶️ Run full AI pipeline (Solutions 1 → 6)", type="primary", disabled=run_disabled, use_container_width=True)

# --------------------------------------------------------------------------
# PIPELINE EXECUTION
# --------------------------------------------------------------------------
def _run_pipeline():
    image = st.session_state.image
    modes = []
    if engine_choice.startswith("Classical"):
        modes = ["classical"]
    elif engine_choice.startswith("Deep"):
        modes = ["deep_learning"]
    else:
        modes = ["classical", "deep_learning"]

    seg_results = {m: seg_mod.segment(image, mode=m) for m in modes}
    primary_mode = modes[0]
    primary_seg = seg_results[primary_mode]

    measurements = meas_mod.compute_measurements(primary_seg, pixel_spacing)
    corr = corr_mod.analyze(measurements["meniscus_thickness_mm"], age, sex)
    implants = implant_mod.rank_implants(measurements, top_n=len(IMPLANT_DB))
    report = report_mod.generate_report(
        measurements, corr, implants[0], age, sex,
        provider=provider, api_key=api_key, model_name=model_name, language=report_language,
    )

    st.session_state.results = {
        "modes": modes,
        "primary_mode": primary_mode,
        "seg_results": seg_results,
        "measurements": measurements,
        "corr": corr,
        "implants": implants,
        "report": report,
        "run_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    st.session_state.overrides = {}
    st.session_state.signed_off = False
    st.session_state.audit_log.append(
        viz_mod.audit_entry("Pipeline run", f"Engine(s): {', '.join(modes)}; age={age}, sex={sex}")
    )


if run_clicked:
    with st.spinner("Running segmentation, measurement, correlation, implant matching & AI reporting..."):
        _run_pipeline()

results = st.session_state.results

if results is None:
    st.markdown(
        '<p class="small-muted">Run the pipeline above to populate Solutions 1–6 below.</p>',
        unsafe_allow_html=True,
    )
    st.stop()

# --------------------------------------------------------------------------
# TABS FOR EACH SOLUTION
# --------------------------------------------------------------------------
tabs = st.tabs([
    "🩻 1–2 · Segmentation",
    "📐 Measurement",
    "📊 3 · OA Correlation",
    "🦿 4 · Implant Matching",
    "📝 5 · AI Report",
    "🔍 6 · Review & Sign-off",
    "🥗 Diet & Health",
    "📈 Roadmap & Comparison",
])

image = st.session_state.image
measurements = results["measurements"]
corr = results["corr"]
implants = results["implants"]
report = results["report"]

# ---- TAB 1: SEGMENTATION ---------------------------------------------------
with tabs[0]:
    st.markdown("### Solutions 1 & 2 — Segmentation")
    seg_cols = st.columns(len(results["seg_results"]))
    for i, (mode, seg) in enumerate(results["seg_results"].items()):
        with seg_cols[i]:
            overlay = seg_mod.build_overlay(image, seg)
            label = "Solution 1 · Classical CV" if mode == "classical" else "Solution 2 · Deep-Learning-style"
            st.markdown(f"**{label}**")
            render_reticle_image(overlay)
            st.caption(seg["engine"])
            st.metric("Joint-space gap (proxy)", f"{seg['joint_gap_px']} px")

    st.markdown("---")
    a1, a2 = st.columns(2)
    with a1:
        st.markdown('<div class="card"><h4>✓ Advantages</h4>', unsafe_allow_html=True)
        if "classical" in results["seg_results"]:
            st.write("**Classical CV:** fast, no training data, fully explainable, works offline / low compute.")
        if "deep_learning" in results["seg_results"]:
            st.write("**Deep-Learning-style:** higher accuracy on complex anatomy, generalizes across modalities, improves as data grows.")
        st.markdown("</div>", unsafe_allow_html=True)
    with a2:
        st.markdown('<div class="card"><h4>⚠ Limitations</h4>', unsafe_allow_html=True)
        if "classical" in results["seg_results"]:
            st.write("**Classical CV:** sensitive to noise/contrast, needs manual threshold tuning, weaker on complex anatomy.")
        if "deep_learning" in results["seg_results"]:
            st.write("**Deep-Learning-style:** needs large labeled datasets & GPU compute in production; a real trained checkpoint is not bundled in this demo (see code comment for the swap-in point).")
        st.markdown("</div>", unsafe_allow_html=True)

# ---- TAB 2: MEASUREMENT ----------------------------------------------------
with tabs[1]:
    st.markdown("### Measurement — pixel geometry → millimetres")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Meniscus thickness", f"{measurements['meniscus_thickness_mm']} mm")
    m2.metric("Femoral AP", f"{measurements['femoral_ap_mm']} mm")
    m3.metric("Femoral ML", f"{measurements['femoral_ml_mm']} mm")
    m4.metric("Tibial AP", f"{measurements['tibial_ap_mm']} mm")
    m5.metric("Tibial ML", f"{measurements['tibial_ml_mm']} mm")
    st.caption(
        f"Derived using pixel spacing = {measurements['pixel_spacing_mm']} mm/px via **{measurements['engine']}**. "
        "AP dimensions on a single frontal view are estimated from measured ML width using literature-typical AP:ML ratios "
        "(see `modules/measurement.py`) — a lateral view or MRI volume would measure AP directly."
    )

# ---- TAB 3: OA CORRELATION -------------------------------------------------
with tabs[2]:
    st.markdown("### Solution 3 — Statistical & Demographic Correlation")
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        band_class = {"Within expected range": "badge-good", "Borderline": "badge-warn", "Elevated": "badge-bad"}[corr["risk_band"]]
        st.markdown(f'<span class="badge {band_class}">OA-likeness: {corr["risk_band"]}</span>', unsafe_allow_html=True)
        st.write(
            f"For a {corr['age']}-year-old {corr['sex'].lower()}, the age/sex-matched normal "
            f"meniscus thickness is **{corr['population_mean_mm']} mm** (SD {corr['population_sd_mm']}), "
            f"vs an illustrative OA-cohort mean of **{corr['oa_cohort_mean_mm']} mm**."
        )
        st.write(f"Patient value **{measurements['meniscus_thickness_mm']} mm** → **{corr['percentile']}th percentile** (z = {corr['z_score']}).")
        st.progress(min(max(corr["oa_likeness"] / 100, 0.0), 1.0), text=f"OA-likeness score: {corr['oa_likeness']}%")
        st.caption("Correlation is not causation — this is a screening signal for clinician review, not a diagnosis.")
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        chart_df = pd.DataFrame({
            "Group": ["OA cohort mean", "Patient", "Normal mean"],
            "Thickness (mm)": [corr["oa_cohort_mean_mm"], measurements["meniscus_thickness_mm"], corr["population_mean_mm"]],
        }).set_index("Group")
        st.bar_chart(chart_df)

# ---- TAB 4: IMPLANT MATCHING ----------------------------------------------
with tabs[3]:
    st.markdown("### Solution 4 — Automated Implant-Size Matching")
    implant_df = pd.DataFrame(implants)
    top3 = implant_df.head(3)
    st.markdown("**Ranked shortlist (best fit first):**")
    st.dataframe(
        top3[["size", "fit_score", "femoral_AP", "femoral_ML", "tibial_AP", "tibial_ML"]]
        .rename(columns={"size": "Implant size", "fit_score": "Fit score (0-100)"}),
        use_container_width=True, hide_index=True,
    )
    st.bar_chart(implant_df.set_index("size")["fit_score"])
    st.caption("Fit score = 100 minus weighted deviation across femoral & tibial AP/ML dimensions vs the spec database. Reference module only — not validated against outcomes.")

# ---- TAB 5: AI REPORT -------------------------------------------------------
with tabs[4]:
    st.markdown("### Solution 5 — AI-Generated Clinical Summary")
    src_badge = "badge-teal" if report["source"] == "llm" else "badge-navy"
    st.markdown(f'<span class="badge {src_badge}">{"LLM-generated" if report["source"]=="llm" else "Offline template"}</span>', unsafe_allow_html=True)
    st.caption(report["note"])
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown(report["text"])
    st.markdown("</div>", unsafe_allow_html=True)
    if st.button("🔄 Regenerate report"):
        with st.spinner("Contacting LLM..."):
            new_report = report_mod.generate_report(
                measurements, corr, implants[0], age, sex,
                provider=provider, api_key=api_key, model_name=model_name, language=report_language,
            )
        st.session_state.results["report"] = new_report
        st.rerun()

# ---- TAB 6: REVIEW & SIGN-OFF ----------------------------------------------
with tabs[5]:
    st.markdown("### Solution 6 — Interactive Visualization & Verification")
    r1, r2 = st.columns([1.3, 1])

    with r1:
        primary_seg = results["seg_results"][results["primary_mode"]]
        overlay = seg_mod.build_overlay(image, primary_seg)
        legend = viz_mod.draw_legend(overlay, [
            ("Meniscus", f"{measurements['meniscus_thickness_mm']} mm"),
            ("Femoral AP x ML", f"{measurements['femoral_ap_mm']} x {measurements['femoral_ml_mm']} mm"),
            ("Tibial AP x ML", f"{measurements['tibial_ap_mm']} x {measurements['tibial_ml_mm']} mm"),
            ("OA-likeness", f"{corr['oa_likeness']}%"),
        ])
        render_reticle_image(legend, caption="AI-proposed measurements overlaid on source image")

    with r2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### Clinician override")
        st.caption("Adjust if the AI measurement looks off, then re-run downstream steps with your corrected value.")
        override_thickness = st.number_input(
            "Corrected meniscus thickness (mm)", value=float(measurements["meniscus_thickness_mm"]),
            min_value=0.5, max_value=15.0, step=0.1,
        )
        if st.button("↻ Re-run correlation, matching & report with override", use_container_width=True):
            new_measurements = dict(measurements)
            new_measurements["meniscus_thickness_mm"] = override_thickness
            new_corr = corr_mod.analyze(override_thickness, age, sex)
            new_implants = implant_mod.rank_implants(new_measurements, top_n=len(IMPLANT_DB))
            new_report = report_mod.generate_report(
                new_measurements, new_corr, new_implants[0], age, sex,
                provider=provider, api_key=api_key, model_name=model_name, language=report_language,
            )
            st.session_state.results.update({
                "measurements": new_measurements, "corr": new_corr,
                "implants": new_implants, "report": new_report,
            })
            st.session_state.audit_log.append(
                viz_mod.audit_entry("Clinician override", f"Meniscus thickness set to {override_thickness} mm")
            )
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### Sign-off")
        clinician_name = st.text_input("Reviewing clinician (name / ID)")
        confirm = st.checkbox("I have visually verified these measurements against the source image.")
        if st.button("✅ Sign off", type="primary", disabled=not confirm or not clinician_name, use_container_width=True):
            st.session_state.signed_off = True
            st.session_state.audit_log.append(
                viz_mod.audit_entry("Sign-off", f"Approved by {clinician_name}")
            )
        if st.session_state.signed_off:
            st.success(f"Signed off ✓ — recorded in audit trail.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("#### Audit trail")
    if st.session_state.audit_log:
        st.dataframe(pd.DataFrame(st.session_state.audit_log), use_container_width=True, hide_index=True)
    else:
        st.caption("No actions logged yet.")

    report_md = (
        f"# KneeIQ Assessment Report\n\n"
        f"Generated: {results['run_at']}  \n"
        f"Patient: {age}-year-old {sex}  \n"
        f"Signed off: {'Yes' if st.session_state.signed_off else 'No'}\n\n"
        f"## Measurements\n"
        f"- Meniscus thickness: {measurements['meniscus_thickness_mm']} mm\n"
        f"- Femoral AP x ML: {measurements['femoral_ap_mm']} x {measurements['femoral_ml_mm']} mm\n"
        f"- Tibial AP x ML: {measurements['tibial_ap_mm']} x {measurements['tibial_ml_mm']} mm\n\n"
        f"## OA Correlation\n"
        f"- Percentile: {corr['percentile']} | OA-likeness: {corr['oa_likeness']}% | Band: {corr['risk_band']}\n\n"
        f"## Top implant match\n"
        f"- Size {implants[0]['size']} (fit score {implants[0]['fit_score']})\n\n"
        f"## AI Summary\n{report['text']}\n\n---\n{DISCLAIMER}\n"
    )
    st.download_button("⬇️ Download full report (Markdown)", report_md, file_name="kneeiq_report.md", use_container_width=True)

# ---- TAB 7: DIET & HEALTH MEASURES -----------------------------------------
with tabs[6]:
    st.markdown("### Diet & Lifestyle Measures")
    st.caption("General, educational guidance — not a prescription. Always confirm any diet or exercise change with a clinician or registered dietitian, especially given the patient's specific history.")
    tips = rec_mod.get_recommendations(corr["risk_band"])

    translation_note = ""
    if report_language != "English":
        # Translate the whole tips block in one request (joined then re-split)
        # so we don't fire a network call per bullet point.
        joined = tips["summary"] + "\n---\n" + "\n".join(tips["diet"]) + "\n---\n" + "\n".join(tips["lifestyle"])
        result = translate_mod.translate_text(joined, report_language)
        if result["translated"]:
            parts = result["text"].split("\n---\n")
            if len(parts) == 3:
                summary_t = parts[0]
                diet_t = [x for x in parts[1].split("\n") if x.strip()]
                lifestyle_t = [x for x in parts[2].split("\n") if x.strip()]
                tips = {"summary": summary_t, "diet": diet_t, "lifestyle": lifestyle_t}
                translation_note = f"Machine-translated to {report_language} (Google Translate)."
        else:
            translation_note = result["note"] or f"Could not translate to {report_language} — showing English."

    band_class = {"Within expected range": "badge-good", "Borderline": "badge-warn", "Elevated": "badge-bad"}[corr["risk_band"]]
    st.markdown(f'<span class="badge {band_class}">Tailored to: {corr["risk_band"]}</span>', unsafe_allow_html=True)
    if translation_note:
        st.caption(translation_note)
    st.write(tips["summary"])

    d1, d2 = st.columns(2)
    with d1:
        st.markdown('<div class="card"><h4>🥗 Diet</h4>', unsafe_allow_html=True)
        for item in tips["diet"]:
            st.markdown(f"- {item}")
        st.markdown("</div>", unsafe_allow_html=True)
    with d2:
        st.markdown('<div class="card"><h4>🏃 Lifestyle & Exercise</h4>', unsafe_allow_html=True)
        for item in tips["lifestyle"]:
            st.markdown(f"- {item}")
        st.markdown("</div>", unsafe_allow_html=True)
    st.caption(DISCLAIMER)

# ---- TAB 8: ROADMAP & COMPARISON ------------------------------------------
with tabs[7]:
    st.markdown("### Comparative analysis of the six solutions")
    comp_df = pd.DataFrame([
        ["1. Classical Image Processing", "High", "High", "Medium", "Medium"],
        ["2. Deep Learning Segmentation", "Low", "Medium", "High", "High"],
        ["3. Statistical Correlation Analysis", "High", "High", "High", "High"],
        ["4. Implant-Size Matching Engine", "Medium", "High", "High", "High"],
        ["5. AI-Generated Reporting", "Medium", "High", "Medium", "Medium"],
        ["6. Visualization Interface", "Medium", "High", "Medium", "High"],
    ], columns=["Solution", "Cost-Effectiveness", "Feasibility", "Scalability", "Sustainability"])
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.markdown("### Phased roadmap")
    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown('<div class="card"><h4>Phase 1 · Foundation</h4><p class="small-muted">Classical image processing (S1) + statistical analysis (S3) for a fast, explainable working pipeline.</p></div>', unsafe_allow_html=True)
    with p2:
        st.markdown('<div class="card"><h4>Phase 2 · Precision</h4><p class="small-muted">Introduce deep-learning segmentation (S2) once labeled data is available, for higher measurement accuracy.</p></div>', unsafe_allow_html=True)
    with p3:
        st.markdown('<div class="card"><h4>Phase 3 · Clinical Utility</h4><p class="small-muted">Layer in implant matching (S4), AI reporting (S5) and the verification interface (S6) for full decision support.</p></div>', unsafe_allow_html=True)

st.markdown(f'<p class="footer-note">{DISCLAIMER}</p>', unsafe_allow_html=True)
