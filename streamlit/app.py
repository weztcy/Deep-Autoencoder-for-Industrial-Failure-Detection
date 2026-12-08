"""Entry point for multipage Streamlit app: Deep Autoencoder for Industrial Failure Detection."""

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


from __future__ import annotations

import streamlit as st

from ui_pages import demo, evaluasi, galeri_kesalahan, ikhtisar

st.set_page_config(
    page_title="Deep Autoencoder for Industrial Failure Detection",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark-theme polish ensuring high contrast, readable tables, and zero horizontal overflow
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0B1120;
        color: #F1F5F9;
        overflow-x: hidden;
    }
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid #1E293B;
    }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 12px 14px;
    }
    div[data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
        font-size: 0.85rem;
    }
    div[data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-size: 1.45rem;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #1E293B;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### ⚙️ Industrial Failure Detection")
    st.caption("Deep Autoencoder · UCI AI4I 2020")

pages = [
    st.Page(ikhtisar.render, title="Ikhtisar", url_path="ikhtisar", icon="📊", default=True),
    st.Page(evaluasi.render, title="Evaluasi", url_path="evaluasi", icon="📈"),
    st.Page(demo.render, title="Demo", url_path="demo", icon="🧪"),
    st.Page(galeri_kesalahan.render, title="Galeri Kesalahan", url_path="galeri-kesalahan", icon="🔍"),
]

nav = st.navigation(pages)
nav.run()
