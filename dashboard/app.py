from collections import Counter
import html
import json
from pathlib import Path
import time

import altair as alt
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
from ultralytics import YOLO


# ============================================================
# CONFIGURATION & CONSTANTS
# ============================================================

st.set_page_config(
    page_title="smartwarehouse | AI Vision Overview",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = PROJECT_ROOT / "experiments" / "warehouse_training" / "warehouse_yolo11"
MODEL_PATH = TRAINING_DIR / "weights" / "best.pt"
SAMPLE_IMAGES_DIR = PROJECT_ROOT / "datasets" / "warehouse_custom" / "raw"

# Completed test-set evaluation metrics
MODEL_METRICS = {
    "mAP50": 52.28,
    "mAP50-95": 36.33,
    "Precision": 70.40,
    "Recall": 53.14,
}

METRIC_DEFINITIONS = [
    ("Precision", "Positive Predictive Value", "Proportion of predicted bounding boxes that match true warehouse objects.", "#22C55E"),
    ("mAP50", "Mean Average Precision @ IoU 0.50", "Measures localization & classification accuracy at a 50% overlap threshold.", "#2563EB"),
    ("Recall", "Detection Sensitivity", "Proportion of ground-truth warehouse objects successfully captured by the model.", "#EC4899"),
    ("mAP50-95", "Mean Average Precision @ IoU 0.50:0.95", "Strict average across 10 IoU thresholds (0.50–0.95) for tight bounding-box precision.", "#6366F1"),
]

NAV_OPTIONS = ["Overview", "Detection Studio", "Model Performance"]


# ============================================================
# DESIGN SYSTEM & GLOBAL STYLES (LIGHT EDITORIAL BENTO)
# ============================================================

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

:root {
    --canvas-bg: #F5F6F8;
    --card-bg: #FFFFFF;
    --card-border: rgba(15, 23, 42, 0.07);
    --card-shadow: 0 1px 2px rgba(15, 23, 42, 0.03), 0 10px 28px rgba(15, 23, 42, 0.04);
    --ink-primary: #111827;
    --ink-secondary: #52525B;
    --ink-muted: #9CA3AF;
    --pill-dark: #18181B;
    --blue-primary: #2563EB;
    --green-primary: #22C55E;
    --pink-primary: #EC4899;
    --amber-primary: #F59E0B;
}

.stApp {
    background-color: var(--canvas-bg);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--ink-primary);
}

.block-container {
    max-width: 1380px;
    padding-top: 1.25rem;
    padding-bottom: 3rem;
}

#MainMenu, footer {
    visibility: hidden;
}
header[data-testid="stHeader"] {
    background: transparent;
}

h1, h2, h3, h4 {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    letter-spacing: -0.025em;
    color: var(--ink-primary) !important;
}

/* Top Navigation Pill Styling */
[data-testid="stSegmentedControl"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

[data-testid="stSegmentedControl"] > div {
    background: transparent !important;
    border: none !important;
    gap: 0.35rem !important;
}

[data-testid="stSegmentedControl"] button {
    border-radius: 999px !important;
    border: none !important;
    background: transparent !important;
    color: #52525B !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.9rem !important;
    font-weight: 500 !important;
    padding: 0.45rem 1.05rem !important;
    transition: all 0.18s ease !important;
}

[data-testid="stSegmentedControl"] button:hover {
    background: rgba(15, 23, 42, 0.05) !important;
    color: #111827 !important;
}

[data-testid="stSegmentedControl"] button[aria-checked="true"],
[data-testid="stSegmentedControl"] button[data-selected="true"] {
    background: #18181B !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 12px rgba(24, 24, 27, 0.16) !important;
}

/* Buttons */
.stButton > button[kind="primary"] {
    background: #18181B;
    border: 1px solid #18181B;
    color: #FFFFFF;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 600;
    border-radius: 999px;
    padding: 0.62rem 1.35rem;
    box-shadow: 0 6px 18px rgba(24, 24, 27, 0.15);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}

.stButton > button[kind="primary"]:hover {
    background: #27272A;
    transform: translateY(-1px);
    box-shadow: 0 10px 22px rgba(24, 24, 27, 0.2);
}

.stButton > button[kind="secondary"],
.stDownloadButton > button {
    background: #FFFFFF;
    border: 1px solid rgba(15, 23, 42, 0.11);
    color: #18181B;
    border-radius: 999px;
    font-weight: 500;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}

.stButton > button[kind="secondary"]:hover,
.stDownloadButton > button:hover {
    border-color: #18181B;
    background: #FAFAFA;
}

/* File Uploader & Tables */
[data-testid="stFileUploaderDropzone"] {
    background: #FFFFFF;
    border: 1.5px dashed rgba(37, 99, 235, 0.28);
    border-radius: 18px;
}

[data-testid="stDataFrame"] {
    background: #FFFFFF;
    border: 1px solid var(--card-border);
    border-radius: 16px;
    box-shadow: var(--card-shadow);
    overflow: hidden;
}

/* Brand & Page Title Bar */
.brand-wrap {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding-top: 0.15rem;
}

.brand-mark {
    width: 30px;
    height: 30px;
    border-radius: 9px;
    background: linear-gradient(135deg, #FB923C 0%, #EA580C 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 4px 10px rgba(234, 88, 12, 0.24);
}

.brand-name {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #111827;
}

.page-title-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    margin: 0.65rem 0 1.2rem 0;
}

.page-title-left {
    display: flex;
    align-items: center;
    gap: 0.75rem;
}

.page-h1 {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 2.35rem;
    font-weight: 600;
    letter-spacing: -0.035em;
    color: #111827;
    line-height: 1.1;
}

.link-chip {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: #FFFFFF;
    border: 1px solid var(--card-border);
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #52525B;
}

.meta-pill-bar {
    display: inline-flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
}

.meta-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.48rem 0.9rem;
    background: #FFFFFF;
    border: 1px solid var(--card-border);
    border-radius: 12px;
    font-size: 0.8rem;
    font-weight: 500;
    color: #374151;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
}

.meta-connector {
    font-size: 0.78rem;
    color: #6B7280;
    padding: 0 0.15rem;
}

.dot-green {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #22C55E;
}

.dot-amber {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #F59E0B;
}

/* Bento White Card */
.bento-card {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 22px;
    padding: 1.35rem 1.45rem;
    box-shadow: var(--card-shadow);
}

.card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.9rem;
}

.card-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.05rem;
    font-weight: 600;
    color: #111827;
}

.card-menu-btn {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: #FFFFFF;
    border: 1px solid rgba(15, 23, 42, 0.08);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #52525B;
    font-size: 0.9rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
}

/* Funnel / Stepped Blue Hatched Chart */
.funnel-stage {
    position: relative;
    padding: 0.4rem 0.25rem 0 0.25rem;
}

.funnel-cols {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    align-items: end;
    height: 255px;
    padding-top: 1.8rem;
    position: relative;
}

.funnel-col {
    position: relative;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
    padding: 0 0.2rem;
    border-left: 1px solid rgba(15, 23, 42, 0.05);
}

.funnel-col:first-child {
    border-left: none;
}

.funnel-col.is-focus {
    background: linear-gradient(180deg, rgba(219, 234, 254, 0.0) 0%, rgba(191, 219, 254, 0.35) 65%, rgba(147, 197, 253, 0.28) 100%);
    border-radius: 14px 14px 0 0;
}

.funnel-col-head {
    position: absolute;
    top: 0;
    left: 0.55rem;
    right: 0.35rem;
}

.funnel-col-label {
    font-size: 0.74rem;
    color: #6B7280;
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.funnel-col-val {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.32rem;
    font-weight: 600;
    color: #9CA3AF;
    margin-top: 0.1rem;
}

.funnel-col.is-focus .funnel-col-label {
    color: #111827;
    font-weight: 600;
}

.funnel-col.is-focus .funnel-col-val {
    color: #111827;
}

.funnel-bar-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    width: 100%;
}

.funnel-cap {
    width: 28px;
    height: 6px;
    border-radius: 999px;
    background: linear-gradient(90deg, #60A5FA, #2563EB);
    margin-bottom: 6px;
    box-shadow: 0 2px 6px rgba(37, 99, 235, 0.28);
}

.funnel-bar {
    width: 100%;
    border-radius: 8px 8px 4px 4px;
    background-image:
        repeating-linear-gradient(
            -45deg,
            rgba(255, 255, 255, 0.26) 0px,
            rgba(255, 255, 255, 0.26) 2px,
            transparent 2px,
            transparent 7px
        ),
        linear-gradient(180deg, #2563EB 0%, #60A5FA 65%, rgba(191, 219, 254, 0.15) 100%);
    position: relative;
}

.funnel-col.is-focus .funnel-bar {
    background-image: linear-gradient(180deg, #1D4ED8 0%, #2563EB 45%, #93C5FD 100%);
    box-shadow: 0 10px 25px rgba(37, 99, 235, 0.24);
}

.floating-tooltip {
    position: absolute;
    top: 46%;
    left: 50%;
    transform: translate(-50%, -50%);
    background: rgba(255, 255, 255, 0.94);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(15, 23, 42, 0.08);
    border-radius: 999px;
    padding: 0.42rem 0.9rem;
    font-size: 0.74rem;
    font-weight: 500;
    color: #111827;
    white-space: nowrap;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
    z-index: 4;
}

/* Frosted Explore Bar */
.explore-dock {
    margin-top: 0.75rem;
    padding: 0.85rem 1rem;
    border-radius: 16px;
    background: linear-gradient(135deg, rgba(219, 234, 254, 0.72) 0%, rgba(239, 246, 255, 0.88) 100%);
    border: 1px solid rgba(147, 197, 253, 0.45);
}

.explore-header {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.78rem;
    font-weight: 500;
    color: #374151;
    margin-bottom: 0.55rem;
}

.explore-input-shell {
    background: #FFFFFF;
    border: 1px solid rgba(15, 23, 42, 0.07);
    border-radius: 12px;
    padding: 0.62rem 0.9rem;
    font-size: 0.82rem;
    color: #374151;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.35rem;
}

.cmd-tag {
    display: inline-block;
    padding: 0.12rem 0.45rem;
    border-radius: 6px;
    background: #FFEDD5;
    border: 1px solid #FDBA74;
    color: #9A3412;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 500;
}

/* Right Summary Card: Hatched Horizontal Progress Bars */
.hero-number {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 2.6rem;
    font-weight: 600;
    letter-spacing: -0.04em;
    color: #111827;
    line-height: 1.05;
    margin: 0.4rem 0 1.35rem 0;
}

.hatch-metric {
    margin-bottom: 1.1rem;
}

.hatch-metric:last-child {
    margin-bottom: 0.15rem;
}

.hatch-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.82rem;
    font-weight: 500;
    color: #6B7280;
    margin-bottom: 0.42rem;
}

.hatch-row strong {
    font-family: 'JetBrains Mono', monospace;
    color: #111827;
    font-weight: 600;
}

.hatch-track {
    width: 100%;
    height: 14px;
    border-radius: 999px;
    background: #F3F4F6;
    overflow: hidden;
}

.hatch-fill {
    height: 100%;
    border-radius: 999px;
    background-image: repeating-linear-gradient(
        -55deg,
        rgba(255, 255, 255, 0.28) 0px,
        rgba(255, 255, 255, 0.28) 2px,
        transparent 2px,
        transparent 6px
    );
}

.fill-green { background-color: #22C55E; }
.fill-blue { background-color: #2563EB; }
.fill-pink { background-color: #EC4899; }
.fill-indigo { background-color: #6366F1; }

/* Bottom Row Widgets */
.pill-badge-float {
    display: inline-block;
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    background: #FFFFFF;
    border: 1px solid rgba(15, 23, 42, 0.08);
    box-shadow: 0 3px 10px rgba(15, 23, 42, 0.07);
    font-size: 0.75rem;
    font-weight: 600;
    color: #111827;
}

/* Dot Equalizer Matrix */
.dot-matrix {
    display: flex;
    align-items: flex-end;
    gap: 5px;
    height: 68px;
}

.dot-col {
    display: flex;
    flex-direction: column-reverse;
    gap: 4px;
}

.dot-cell {
    width: 8px;
    height: 8px;
    border-radius: 50%;
}

/* Insights Atmospheric Gradient Card */
.insights-card {
    position: relative;
    border-radius: 22px;
    padding: 1.35rem 1.45rem;
    min-height: 220px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    color: #FFFFFF;
    background:
        radial-gradient(circle at 80% 10%, rgba(251, 146, 60, 0.9) 0%, transparent 52%),
        radial-gradient(circle at 15% 20%, rgba(253, 186, 116, 0.65) 0%, transparent 50%),
        linear-gradient(155deg, #93C5FD 0%, #60A5FA 42%, #2563EB 100%);
    box-shadow: 0 12px 30px rgba(37, 99, 235, 0.18);
    overflow: hidden;
}

.insights-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    width: fit-content;
    padding: 0.3rem 0.7rem;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.28);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 255, 255, 0.4);
    font-size: 0.74rem;
    font-weight: 600;
    color: #FFFFFF;
}

.insights-big {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 3rem;
    font-weight: 600;
    letter-spacing: -0.04em;
    line-height: 1;
    color: #FFFFFF;
    margin: 0.65rem 0 0.35rem 0;
}

.insights-copy {
    font-size: 0.82rem;
    line-height: 1.4;
    color: rgba(255, 255, 255, 0.92);
}

/* Taxonomy & Capability Chips */
.chip-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}

.tax-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.38rem;
    padding: 0.34rem 0.72rem;
    border-radius: 999px;
    background: #F9FAFB;
    border: 1px solid rgba(15, 23, 42, 0.08);
    font-size: 0.78rem;
    font-weight: 500;
    color: #1F2937;
}

.tax-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: #2563EB;
    font-weight: 600;
}

.status-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.55rem 0.85rem;
    margin-bottom: 0.45rem;
    border-radius: 12px;
    background: #F9FAFB;
    border: 1px solid rgba(15, 23, 42, 0.06);
    font-size: 0.84rem;
    color: #1F2937;
}

.badge-active {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    font-weight: 600;
    padding: 0.16rem 0.52rem;
    border-radius: 999px;
    background: #DCFCE7;
    color: #15803D;
}

.badge-planned {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    font-weight: 600;
    padding: 0.16rem 0.52rem;
    border-radius: 999px;
    background: #FEF3C7;
    color: #B45309;
}

/* Studio Viewport Frames */
.vp-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.7rem 1rem;
    background: #FFFFFF;
    border: 1px solid var(--card-border);
    border-bottom: 1px solid rgba(15, 23, 42, 0.05);
    border-radius: 18px 18px 0 0;
    font-size: 0.78rem;
    font-weight: 600;
    color: #111827;
}

.vp-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 500;
    color: #6B7280;
}

.empty-box {
    background: #FFFFFF;
    border: 1.5px dashed rgba(15, 23, 42, 0.13);
    border-radius: 18px;
    padding: 2.2rem 1.5rem;
    text-align: center;
    color: #6B7280;
    font-size: 0.88rem;
}

.empty-box code {
    font-family: 'JetBrains Mono', monospace;
    background: #EFF6FF;
    color: #1D4ED8;
    padding: 0.15rem 0.45rem;
    border-radius: 6px;
}

.kpi-mini-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.9rem;
    margin: 0.9rem 0 1.1rem 0;
}

@media (max-width: 900px) {
    .kpi-mini-grid { grid-template-columns: 1fr; }
    .funnel-cols { grid-template-columns: repeat(2, minmax(0, 1fr)); height: auto; }
}
</style>
"""


# ============================================================
# MODEL & DATA HELPERS
# ============================================================

@st.cache_resource
def load_model():
    """Load the custom-trained YOLO11 warehouse object detection model."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at: {MODEL_PATH}")
    return YOLO(str(MODEL_PATH))


def get_model_status():
    """Inspect weight availability and extract class names safely."""
    if not MODEL_PATH.exists():
        return False, 0.0, {}
    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    try:
        model = load_model()
        return True, size_mb, dict(model.names)
    except Exception:
        return False, size_mb, {}


def get_sample_images():
    """Return available raw warehouse sample frames for quick testing."""
    if not SAMPLE_IMAGES_DIR.exists():
        return []
    return sorted(
        p for p in SAMPLE_IMAGES_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )


def init_session_state():
    """Initialize required Streamlit session state keys."""
    if "detection_history" not in st.session_state:
        st.session_state.detection_history = []
    if "last_detection" not in st.session_state:
        st.session_state.last_detection = None
    if "last_nav_view" not in st.session_state:
        st.session_state.last_nav_view = NAV_OPTIONS[0]


# ============================================================
# REFERENCE-INSPIRED VISUAL COMPONENTS
# ============================================================

def render_top_navbar():
    """Render the minimalist top brand bar and pill navigation."""
    nav_left, nav_right = st.columns([1.2, 2.2], vertical_alignment="center")

    with nav_left:
        st.html(
            """
            <div class="brand-wrap">
                <div class="brand-mark">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round">
                        <rect x="4" y="4" width="16" height="16" rx="3"/>
                        <path d="M9 15L15 9"/>
                    </svg>
                </div>
                <span class="brand-name">smartwarehouse</span>
            </div>
            """
        )

    with nav_right:
        if st.session_state.get("nav_view") is None:
            st.session_state.nav_view = st.session_state.last_nav_view

        active_view = st.segmented_control(
            "Navigation",
            options=NAV_OPTIONS,
            key="nav_view",
            selection_mode="single",
            label_visibility="collapsed",
        )
        if active_view is None:
            active_view = st.session_state.last_nav_view
        else:
            st.session_state.last_nav_view = active_view

    return active_view


def render_page_title_row(title: str, model_ready: bool, class_count: int, weight_mb: float):
    """Render the oversized page title with capsule status pills."""
    dot_cls = "dot-green" if model_ready else "dot-amber"
    weight_label = f"best.pt · {weight_mb:.1f} MB" if model_ready else "weights missing"
    runs = len(st.session_state.detection_history)

    st.html(
        f"""
        <div class="page-title-row">
            <div class="page-title-left">
                <span class="page-h1">{html.escape(title)}</span>
                <span class="link-chip" title="Ultralytics YOLO11n">
                    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/>
                        <path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/>
                    </svg>
                </span>
            </div>
            <div class="meta-pill-bar">
                <span class="meta-pill">
                    <span class="{dot_cls}"></span>
                    <span>YOLO11n · {class_count or 25} Classes</span>
                </span>
                <span class="meta-connector">model</span>
                <span class="meta-pill">
                    <span>{weight_label}</span>
                </span>
                <span class="meta-pill">
                    <span>{runs} Session Runs</span>
                </span>
            </div>
        </div>
        """
    )


def render_evaluation_funnel_card():
    """Render the wide royal-blue diagonal-hatched evaluation funnel card."""
    columns = [
        ("Precision", f"{MODEL_METRICS['Precision']:.1f}%", 92, False),
        ("Recall", f"{MODEL_METRICS['Recall']:.1f}%", 72, False),
        ("mAP50", f"{MODEL_METRICS['mAP50']:.1f}%", 70, True),
        ("mAP50-95", f"{MODEL_METRICS['mAP50-95']:.1f}%", 50, False),
    ]

    cols_html = []
    for label, val, height_pct, is_focus in columns:
        focus_cls = "is-focus" if is_focus else ""
        tooltip = (
            '<div class="floating-tooltip">mAP50: <strong>52.28%</strong> · Precision: <strong>70.40%</strong> · Recall: <strong>53.14%</strong></div>'
            if is_focus
            else ""
        )
        cols_html.append(
            f"""
            <div class="funnel-col {focus_cls}">
                <div class="funnel-col-head">
                    <div class="funnel-col-label">{html.escape(label)}</div>
                    <div class="funnel-col-val">{html.escape(val)}</div>
                </div>
                <div class="funnel-bar-wrap" style="height: {height_pct}%; justify-content: flex-end;">
                    <div class="funnel-cap"></div>
                    <div class="funnel-bar" style="height: 100%;">{tooltip}</div>
                </div>
            </div>
            """
        )

    st.html(
        f"""
        <div class="bento-card">
            <div class="card-head">
                <span class="card-title">Model Evaluation Funnel</span>
                <span class="card-menu-btn">•••</span>
            </div>
            <div class="funnel-stage">
                <div class="funnel-cols">
                    {"".join(cols_html)}
                </div>
            </div>
            <div class="explore-dock">
                <div class="explore-header">
                    <span>✦</span>
                    <span>What would you like to explore next?</span>
                </div>
                <div class="explore-input-shell">
                    <span>Inspect live warehouse object predictions in</span>
                    <span class="cmd-tag">/detection-studio</span>
                    <span>or inspect training curves in</span>
                    <span class="cmd-tag">/model-performance</span>
                </div>
            </div>
        </div>
        """
    )


def render_hatched_summary_card():
    """Render the right-side hero card with green/blue/pink hatched progress bars."""
    bars = [
        ("Precision (IoU)", MODEL_METRICS["Precision"], "fill-green"),
        ("mAP50 Score", MODEL_METRICS["mAP50"], "fill-blue"),
        ("Recall Rate", MODEL_METRICS["Recall"], "fill-pink"),
        ("mAP50-95 Strict", MODEL_METRICS["mAP50-95"], "fill-indigo"),
    ]
    bars_html = "".join(
        f"""
        <div class="hatch-metric">
            <div class="hatch-row">
                <span>{html.escape(label)}</span>
                <strong>{val:.2f}%</strong>
            </div>
            <div class="hatch-track">
                <div class="hatch-fill {cls}" style="width: {max(6, min(100, val)):.1f}%;"></div>
            </div>
        </div>
        """
        for label, val, cls in bars
    )

    st.html(
        f"""
        <div class="bento-card" style="height: 100%;">
            <div class="card-head">
                <span class="card-title">Model Accuracy</span>
                <span class="card-menu-btn">•••</span>
            </div>
            <div class="hero-number">{MODEL_METRICS['Precision']:.1f}%</div>
            {bars_html}
        </div>
        """
    )


def render_pink_stepped_card():
    """Render bottom-left card with pink stepped SVG curve + hairline bars."""
    heights = [18, 22, 26, 20, 38, 48, 44, 58, 52, 42, 46, 30, 36, 40, 28, 24]
    bars_svg = []
    step_points = []
    width = 280
    base_y = 95
    col_w = width / len(heights)

    for idx, h in enumerate(heights):
        x = idx * col_w
        y = base_y - h
        bars_svg.append(
            f'<rect x="{x + 2:.1f}" y="{y:.1f}" width="{col_w - 5:.1f}" height="{h:.1f}" rx="2" fill="rgba(236, 72, 153, 0.14)"/>'
        )
        step_points.append(f"{x:.1f},{y:.1f}")
        step_points.append(f"{x + col_w:.1f},{y:.1f}")

    peak_idx = 7
    peak_x = peak_idx * col_w + (col_w / 2)
    peak_y = base_y - heights[peak_idx]

    st.html(
        f"""
        <div class="bento-card" style="height: 100%;">
            <div class="card-head">
                <span class="card-title">Recall Stability</span>
                <span class="card-menu-btn">•••</span>
            </div>
            <div style="display:flex; justify-content:center; margin-bottom:0.25rem;">
                <span class="pill-badge-float">{MODEL_METRICS['Recall']:.1f}%</span>
            </div>
            <svg viewBox="0 0 {width} 102" width="100%" height="106" preserveAspectRatio="none">
                {"".join(bars_svg)}
                <polyline fill="none" stroke="#EC4899" stroke-width="2.2" points="{" ".join(step_points)}"/>
                <circle cx="{peak_x:.1f}" cy="{peak_y:.1f}" r="4" fill="#EC4899" stroke="#FFFFFF" stroke-width="1.5"/>
            </svg>
        </div>
        """
    )


def render_dot_matrix_card(class_count: int):
    """Render bottom-middle card with hero count and green dot equalizer matrix."""
    # 11 columns of dot heights matching the reference visual rhythm
    pattern = [1, 2, 1, 4, 6, 3, 2, 1, 1, 1, 1]
    cols_html = []
    for col_idx, count in enumerate(pattern):
        dots = []
        for row_idx in range(count):
            if col_idx == 4:
                color = "#15803D" if row_idx < 4 else "#22C55E"
            elif col_idx in (3, 5):
                color = "#4ADE80"
            else:
                color = "#BBF7D0"
            dots.append(f'<span class="dot-cell" style="background:{color};"></span>')
        cols_html.append(f'<div class="dot-col">{"".join(dots)}</div>')

    runs = len(st.session_state.detection_history)
    st.html(
        f"""
        <div class="bento-card" style="height: 100%;">
            <div class="card-head">
                <span class="card-title">Supported Classes</span>
                <span class="card-menu-btn">•••</span>
            </div>
            <div style="display:flex; justify-content:center; margin-bottom:0.45rem;">
                <span class="pill-badge-float">Peak: YOLO11n</span>
            </div>
            <div style="display:flex; align-items:flex-end; justify-content:space-between; gap:0.75rem; margin-top:0.35rem;">
                <div>
                    <div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:2.35rem; font-weight:600; color:#111827; line-height:1;">
                        {class_count or 25}
                    </div>
                    <div style="font-size:0.74rem; color:#6B7280; margin-top:0.35rem;">object categories</div>
                </div>
                <div class="dot-matrix">{"".join(cols_html)}</div>
                <div style="text-align:right;">
                    <div style="font-size:0.72rem; color:#6B7280;">session runs</div>
                    <div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:1.15rem; font-weight:600; color:#111827;">+{runs}</div>
                </div>
            </div>
        </div>
        """
    )


def render_insights_card():
    """Render bottom-right warm-peach-to-blue atmospheric gradient Insights card."""
    st.html(
        f"""
        <div class="insights-card" style="height: 100%;">
            <div class="insights-pill">💡 Insights</div>
            <div>
                <div class="insights-big">{MODEL_METRICS['mAP50']:.1f}%</div>
                <div class="insights-copy">
                    Test mAP50 achieved across 25 warehouse classes with <strong>{MODEL_METRICS['Precision']:.1f}%</strong> precision.
                </div>
            </div>
        </div>
        """
    )


def build_light_category_chart(count_df: pd.DataFrame) -> alt.Chart:
    """Create a light-mode Altair bar chart matching the royal-blue palette."""
    bars = (
        alt.Chart(count_df)
        .mark_bar(cornerRadiusTopRight=7, cornerRadiusBottomRight=7, height=22)
        .encode(
            x=alt.X(
                "Count:Q",
                title="Detected Objects",
                axis=alt.Axis(tickMinStep=1, gridColor="#F1F5F9", labelColor="#6B7280", titleColor="#6B7280"),
            ),
            y=alt.Y(
                "Object:N",
                sort="-x",
                title=None,
                axis=alt.Axis(labelColor="#111827", labelFontSize=12),
            ),
            color=alt.Color("Count:Q", scale=alt.Scale(range=["#60A5FA", "#2563EB"]), legend=None),
            tooltip=["Object:N", "Count:Q"],
        )
    )
    labels = bars.mark_text(align="left", dx=6, color="#111827", font="JetBrains Mono", fontSize=11).encode(
        text="Count:Q"
    )
    return (
        (bars + labels)
        .properties(height=max(180, len(count_df) * 34), background="transparent")
        .configure_view(strokeWidth=0)
    )


def build_light_benchmark_chart() -> alt.Chart:
    """Create a light-mode Altair horizontal benchmark comparison chart."""
    bench_df = pd.DataFrame(
        [
            {"Metric": metric, "Score": MODEL_METRICS[metric], "Color": color}
            for metric, _, _, color in METRIC_DEFINITIONS
        ]
    )
    bars = (
        alt.Chart(bench_df)
        .mark_bar(cornerRadiusTopRight=8, cornerRadiusBottomRight=8, height=26)
        .encode(
            x=alt.X(
                "Score:Q",
                scale=alt.Scale(domain=[0, 100]),
                title="Evaluation Score (%)",
                axis=alt.Axis(gridColor="#F1F5F9", labelColor="#6B7280", titleColor="#6B7280"),
            ),
            y=alt.Y(
                "Metric:N",
                sort=None,
                title=None,
                axis=alt.Axis(labelColor="#111827", labelFontSize=12),
            ),
            color=alt.Color("Color:N", scale=None, legend=None),
            tooltip=["Metric:N", alt.Tooltip("Score:Q", format=".2f")],
        )
    )
    text = bars.mark_text(align="left", dx=8, color="#111827", font="JetBrains Mono", fontSize=12).encode(
        text=alt.Text("Score:Q", format=".2f")
    )
    return (
        (bars + text)
        .properties(height=210, background="transparent")
        .configure_view(strokeWidth=0)
    )


# ============================================================
# PAGE RENDERERS
# ============================================================

def render_overview_page(class_names: dict):
    """Render the Overview view inspired by the clean editorial bento grid."""
    top_left, top_right = st.columns([2.1, 1], gap="medium")
    with top_left:
        render_evaluation_funnel_card()
    with top_right:
        render_hatched_summary_card()

    st.html('<div style="height: 0.9rem;"></div>')

    bot_1, bot_2, bot_3 = st.columns([1, 1.15, 0.9], gap="medium")
    with bot_1:
        render_pink_stepped_card()
    with bot_2:
        render_dot_matrix_card(len(class_names))
    with bot_3:
        render_insights_card()

    st.html('<div style="height: 0.9rem;"></div>')

    cap_left, cap_right = st.columns([1.25, 1], gap="medium")

    with cap_left:
        chips = "".join(
            f'<span class="tax-chip"><span class="tax-num">{idx:02d}</span>{html.escape(str(name))}</span>'
            for idx, name in sorted(class_names.items())
        )
        if not chips:
            chips = '<div class="empty-box">Load <code>best.pt</code> to display the 25 trained warehouse classes.</div>'

        st.html(
            f"""
            <div class="bento-card" style="height:100%;">
                <div class="card-head">
                    <span class="card-title">Warehouse Object Taxonomy</span>
                    <span class="meta-pill">{len(class_names) or 25} Labels</span>
                </div>
                <div class="chip-grid">{chips}</div>
            </div>
            """
        )

    with cap_right:
        active_items = [
            "Warehouse object detection",
            "Multi-class classification (25 labels)",
            "Bounding-box spatial localization",
            "Per-class object counting & export",
        ]
        planned_items = [
            "Video object tracking",
            "Warehouse zone analytics",
            "Dynamic obstacle identification",
            "AMR simulation integration",
        ]
        rows = "".join(
            f'<div class="status-row"><span>{html.escape(item)}</span><span class="badge-active">ACTIVE</span></div>'
            for item in active_items
        ) + "".join(
            f'<div class="status-row"><span>{html.escape(item)}</span><span class="badge-planned">PLANNED</span></div>'
            for item in planned_items
        )

        st.html(
            f"""
            <div class="bento-card" style="height:100%;">
                <div class="card-head">
                    <span class="card-title">System Capabilities</span>
                    <span class="card-menu-btn">•••</span>
                </div>
                {rows}
            </div>
            """
        )

    st.html('<div style="height: 1rem;"></div>')
    st.subheader("Recent Detection Activity")

    history = st.session_state.detection_history
    if history:
        history_df = pd.DataFrame(history)
        st.dataframe(
            history_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Average Confidence": st.column_config.ProgressColumn(
                    "Average Confidence",
                    format="%.2f%%",
                    min_value=0,
                    max_value=100,
                ),
            },
        )
        _, clear_col = st.columns([5, 1])
        with clear_col:
            if st.button("Clear History", width="stretch"):
                st.session_state.detection_history = []
                st.rerun()
    else:
        st.html(
            """
            <div class="empty-box">
                No detections logged yet. Open <code>Detection Studio</code> in the top bar to analyze an image.
            </div>
            """
        )


def render_detection_studio():
    """Render the interactive Object Detection Studio in the light bento theme."""
    sample_paths = get_sample_images()

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.2, 1.8, 1.1], gap="medium")

    with ctrl_col1:
        source_options = ["Upload Image"] + (["Sample Warehouse Frames"] if sample_paths else [])
        source_mode = st.radio(
            "Input Source",
            source_options,
            horizontal=True,
        )

    image = None
    image_name = None

    with ctrl_col2:
        if source_mode == "Upload Image":
            uploaded_file = st.file_uploader(
                "Upload Warehouse Image",
                type=["jpg", "jpeg", "png", "bmp"],
                label_visibility="collapsed",
            )
            if uploaded_file is not None:
                image = Image.open(uploaded_file).convert("RGB")
                image_name = uploaded_file.name
        else:
            selected_sample = st.selectbox(
                "Select Raw Frame",
                sample_paths,
                format_func=lambda p: p.name,
            )
            if selected_sample is not None:
                image = Image.open(selected_sample).convert("RGB")
                image_name = selected_sample.name

    with ctrl_col3:
        confidence = st.slider(
            "Detection Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
        )
        run_clicked = st.button(
            "Run Object Detection",
            type="primary",
            width="stretch",
            disabled=image is None,
        )

    if image is None:
        st.html(
            """
            <div class="empty-box" style="margin-top: 1rem;">
                Upload a warehouse image (<code>JPG</code>, <code>PNG</code>, <code>BMP</code>) or pick a sample frame to begin object detection.
            </div>
            """
        )
        return

    last = st.session_state.last_detection
    if last is not None and last.get("image_name") != image_name:
        st.session_state.last_detection = None
        last = None

    if run_clicked:
        try:
            with st.spinner("Running YOLO11 object detection..."):
                t0 = time.perf_counter()
                model = load_model()
                image_array = np.array(image)
                results = model.predict(
                    source=image_array,
                    conf=confidence,
                    verbose=False,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                result = results[0]

                annotated_bgr = result.plot()
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

                detections = []
                for box in result.boxes:
                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]
                    score = float(box.conf[0])
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
                    detections.append(
                        {
                            "Object": class_name,
                            "Confidence": round(score * 100, 2),
                            "X1": round(x1, 2),
                            "Y1": round(y1, 2),
                            "X2": round(x2, 2),
                            "Y2": round(y2, 2),
                        }
                    )

                counts = Counter(item["Object"] for item in detections)
                avg_confidence = (
                    float(np.mean([item["Confidence"] for item in detections]))
                    if detections
                    else 0.0
                )

                payload = {
                    "image_name": image_name,
                    "confidence_threshold": confidence,
                    "latency_ms": round(elapsed_ms, 1),
                    "annotated_rgb": annotated_rgb,
                    "detections": detections,
                    "counts": dict(counts),
                    "total_objects": len(detections),
                    "unique_classes": len(counts),
                    "avg_confidence": round(avg_confidence, 2),
                }
                st.session_state.last_detection = payload
                last = payload

                st.session_state.detection_history.append(
                    {
                        "Image": image_name,
                        "Threshold": f"{confidence:.2f}",
                        "Total Objects": len(detections),
                        "Unique Classes": len(counts),
                        "Average Confidence": round(avg_confidence, 2),
                    }
                )
        except Exception as exc:
            st.error(f"Detection failed: {exc}")
            return

    width_px, height_px = image.size
    vp_left, vp_right = st.columns(2, gap="medium")

    with vp_left:
        st.html(
            f"""
            <div class="vp-header">
                <span>Original Image</span>
                <span class="vp-meta">{html.escape(image_name)} · {width_px}×{height_px}px</span>
            </div>
            """
        )
        st.image(image, width="stretch")

    with vp_right:
        if last is not None:
            st.html(
                f"""
                <div class="vp-header">
                    <span>Detection Results</span>
                    <span class="vp-meta">{last['total_objects']} objects · {last['latency_ms']} ms</span>
                </div>
                """
            )
            st.image(last["annotated_rgb"], width="stretch")
        else:
            st.html(
                """
                <div class="vp-header">
                    <span>Detection Results</span>
                    <span class="vp-meta">Ready for inference</span>
                </div>
                <div class="empty-box" style="border-radius: 0 0 18px 18px; padding: 4.5rem 1.5rem;">
                    Click <strong>Run Object Detection</strong> to inspect bounding-box predictions.
                </div>
                """
            )

    if last is None:
        return

    st.html(
        f"""
        <div class="kpi-mini-grid">
            <div class="bento-card">
                <div class="card-title" style="font-size:0.86rem; color:#6B7280;">Total Objects</div>
                <div class="hero-number" style="margin:0.35rem 0 0.2rem 0;">{last['total_objects']}</div>
                <div style="font-size:0.78rem; color:#6B7280;">Threshold ≥ {last['confidence_threshold']:.2f}</div>
            </div>
            <div class="bento-card">
                <div class="card-title" style="font-size:0.86rem; color:#6B7280;">Unique Classes</div>
                <div class="hero-number" style="margin:0.35rem 0 0.2rem 0;">{last['unique_classes']}</div>
                <div style="font-size:0.78rem; color:#6B7280;">Distinct warehouse categories</div>
            </div>
            <div class="bento-card">
                <div class="card-title" style="font-size:0.86rem; color:#6B7280;">Average Confidence</div>
                <div class="hero-number" style="margin:0.35rem 0 0.2rem 0;">{last['avg_confidence']:.2f}%</div>
                <div style="font-size:0.78rem; color:#6B7280;">Inference latency: {last['latency_ms']} ms</div>
            </div>
        </div>
        """
    )

    detections = last["detections"]
    counts = last["counts"]

    if not detections:
        st.warning("No objects detected. Try lowering the confidence threshold.")
        return

    count_df = (
        pd.DataFrame(list(counts.items()), columns=["Object", "Count"])
        .sort_values("Count", ascending=False)
        .reset_index(drop=True)
    )
    count_df["Share %"] = (count_df["Count"] / last["total_objects"] * 100).round(1)

    chart_col, table_col = st.columns([1.35, 1], gap="medium")
    with chart_col:
        st.subheader("Detected Object Categories")
        st.altair_chart(build_light_category_chart(count_df), width="stretch")

    with table_col:
        st.subheader("Category Breakdown")
        st.dataframe(
            count_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Share %": st.column_config.ProgressColumn("Share", format="%.1f%%", min_value=0, max_value=100),
            },
        )

    st.subheader("Individual Detection Details")
    detection_df = pd.DataFrame(detections)
    st.dataframe(
        detection_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Confidence": st.column_config.ProgressColumn("Confidence", format="%.2f%%", min_value=0, max_value=100),
            "X1": st.column_config.NumberColumn("X1", format="%.2f"),
            "Y1": st.column_config.NumberColumn("Y1", format="%.2f"),
            "X2": st.column_config.NumberColumn("X2", format="%.2f"),
            "Y2": st.column_config.NumberColumn("Y2", format="%.2f"),
        },
    )

    exp_1, exp_2, _ = st.columns([1, 1, 3])
    with exp_1:
        st.download_button(
            "Download JSON Report",
            data=json.dumps(
                {
                    "image": last["image_name"],
                    "confidence_threshold": last["confidence_threshold"],
                    "total_objects": last["total_objects"],
                    "counts": counts,
                    "detections": detections,
                },
                indent=2,
            ),
            file_name=f"{Path(last['image_name']).stem}_detections.json",
            mime="application/json",
            width="stretch",
        )
    with exp_2:
        st.download_button(
            "Download CSV Table",
            data=detection_df.to_csv(index=False),
            file_name=f"{Path(last['image_name']).stem}_detections.csv",
            mime="text/csv",
            width="stretch",
        )


def render_model_performance():
    """Render the Model Performance view with hatched bars, benchmark chart, and artifacts."""
    left_col, right_col = st.columns([1.25, 1], gap="medium")

    with left_col:
        st.html(
            """
            <div class="bento-card" style="margin-bottom:0.75rem;">
                <div class="card-head">
                    <span class="card-title">Test Dataset Benchmark</span>
                    <span class="meta-pill">Completed Evaluation</span>
                </div>
            </div>
            """
        )
        st.altair_chart(build_light_benchmark_chart(), width="stretch")

    with right_col:
        render_hatched_summary_card()

    st.html('<div style="height: 0.75rem;"></div>')

    defs_html = "".join(
        f"""
        <div class="status-row" style="flex-direction:column; align-items:flex-start; gap:0.2rem; padding:0.75rem 0.95rem;">
            <div style="display:flex; width:100%; justify-content:space-between; align-items:center;">
                <strong style="color:{color}; font-family:'Plus Jakarta Sans',sans-serif;">{html.escape(name)} — {MODEL_METRICS[name]:.2f}%</strong>
                <span style="font-size:0.74rem; color:#6B7280;">{html.escape(title)}</span>
            </div>
            <span style="font-size:0.8rem; color:#374151;">{html.escape(desc)}</span>
        </div>
        """
        for name, title, desc, color in METRIC_DEFINITIONS
    )
    st.html(
        f"""
        <div class="bento-card">
            <div class="card-head">
                <span class="card-title">Understanding the Metrics</span>
                <span class="card-menu-btn">•••</span>
            </div>
            {defs_html}
        </div>
        """
    )

    st.html('<div style="height: 1rem;"></div>')
    st.subheader("Training Results")

    results_image = TRAINING_DIR / "results.png"
    confusion_image = TRAINING_DIR / "confusion_matrix.png"

    art_left, art_right = st.columns(2, gap="medium")

    with art_left:
        st.html('<div class="vp-header"><span>Training &amp; Validation Curves</span><span class="vp-meta">results.png</span></div>')
        if results_image.exists():
            st.image(str(results_image), width="stretch")
        else:
            st.html(
                """
                <div class="empty-box" style="border-radius: 0 0 18px 18px;">
                    <code>results.png</code> not found in <code>experiments/warehouse_training/warehouse_yolo11/</code>.<br/>
                    Run <code>python -m computer_vision.train_custom_model</code> to generate training curves.
                </div>
                """
            )

    with art_right:
        st.html('<div class="vp-header"><span>Confusion Matrix</span><span class="vp-meta">confusion_matrix.png</span></div>')
        if confusion_image.exists():
            st.image(str(confusion_image), width="stretch")
        else:
            st.html(
                """
                <div class="empty-box" style="border-radius: 0 0 18px 18px;">
                    <code>confusion_matrix.png</code> not found in <code>experiments/warehouse_training/warehouse_yolo11/</code>.<br/>
                    Run <code>python -m computer_vision.train_custom_model</code> to generate evaluation plots.
                </div>
                """
            )

    st.caption("Performance values shown above are from the completed test evaluation, not live calculations.")


# ============================================================
# MAIN APPLICATION ENTRY
# ============================================================

def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()

    model_ready, weight_mb, class_names = get_model_status()
    active_view = render_top_navbar()
    render_page_title_row(active_view, model_ready, len(class_names), weight_mb)

    if active_view == "Overview":
        render_overview_page(class_names)
    elif active_view == "Detection Studio":
        render_detection_studio()
    else:
        render_model_performance()


if __name__ == "__main__":
    main()
