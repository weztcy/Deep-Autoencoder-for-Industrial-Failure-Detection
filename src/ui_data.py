"""Cached data loaders, dark-theme Plotly helpers, and artifact checks for Streamlit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    METRICS_DIR,
    MODELS_DIR,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    SENSOR_SHORT_NAMES,
)
from src.inference import InferenceBundle, load_inference_bundle

DARK_CARD_BG = "#111827"
DARK_PLOT_BG = "#0F172A"
TEXT_COLOR = "#F1F5F9"
MUTED_COLOR = "#94A3B8"
SKY = "#38BDF8"
AMBER = "#F59E0B"
ROSE = "#F43F5E"
EMERALD = "#10B981"
GRID_COLOR = "#1E293B"


def check_required_artifacts() -> list[str]:
    """Return list of missing required artifact paths, if any."""
    required = [
        PROCESSED_DIR / "eda_summary.json",
        PROCESSED_DIR / "split_manifest.json",
        PROCESSED_DIR / "distribution_shift.csv",
        PROCESSED_DIR / "audit_inconsistencies.csv",
        MODELS_DIR / "best_autoencoder.pt",
        MODELS_DIR / "preprocessor.joblib",
        MODELS_DIR / "threshold_config.json",
        METRICS_DIR / "model_comparison.csv",
        METRICS_DIR / "breakdown_by_type.csv",
        METRICS_DIR / "breakdown_by_mode.csv",
        METRICS_DIR / "test_predictions.csv",
        METRICS_DIR / "training_history.csv",
        METRICS_DIR / "run_metadata.json",
    ]
    return [str(p) for p in required if not p.exists()]


@st.cache_data(show_spinner=False)
def load_json_artifact(path_str: str) -> dict[str, Any]:
    with Path(path_str).open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_csv_artifact(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str, encoding="utf-8")


@st.cache_resource(show_spinner=False)
def get_cached_inference_bundle() -> InferenceBundle:
    return load_inference_bundle(models_dir=MODELS_DIR, device="cpu")


def apply_plotly_dark_layout(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    """Apply consistent high-contrast dark theme styling to Plotly figures."""
    fig.update_layout(
        title={"text": title, "font": {"color": TEXT_COLOR, "size": 15}},
        paper_bgcolor=DARK_CARD_BG,
        plot_bgcolor=DARK_PLOT_BG,
        font={"color": TEXT_COLOR, "family": "sans-serif", "size": 12},
        height=height,
        margin={"l": 55, "r": 25, "t": 50, "b": 50},
        legend={
            "bgcolor": "rgba(15, 23, 42, 0.85)",
            "bordercolor": "#334155",
            "borderwidth": 1,
            "font": {"color": TEXT_COLOR},
        },
        xaxis={"gridcolor": GRID_COLOR, "zerolinecolor": "#334155"},
        yaxis={"gridcolor": GRID_COLOR, "zerolinecolor": "#334155"},
    )
    return fig


def make_pr_curve_figure(
    df_eval: pd.DataFrame,
    model_score_cols: dict[str, tuple[str, str, float]],
    selected_model: str,
) -> go.Figure:
    """Build interactive dark-theme Precision-Recall curve for filtered test rows."""
    from sklearn.metrics import average_precision_score, precision_recall_curve

    y_true = df_eval["Machine failure"].to_numpy(dtype=int)
    fig = go.Figure()

    if len(y_true) == 0 or y_true.sum() == 0 or y_true.sum() == len(y_true):
        apply_plotly_dark_layout(
            fig, "Precision-Recall Curve (Insufficient Class Support for Filter)", height=380
        )
        fig.add_annotation(
            text="Filter ini tidak memiliki kombinasi kelas Normal & Failure yang cukup.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"color": AMBER, "size": 14},
        )
        return fig

    colors = {
        "Deep Autoencoder": SKY,
        "Robust Z-Score": AMBER,
        "Isolation Forest": ROSE,
    }
    for name, (score_col, _, thr) in model_score_cols.items():
        scores = df_eval[score_col].to_numpy(dtype=float)
        prec, rec, _ = precision_recall_curve(y_true, scores)
        ap = float(average_precision_score(y_true, scores))
        is_sel = name == selected_model
        fig.add_trace(
            go.Scatter(
                x=rec,
                y=prec,
                mode="lines",
                name=f"{name} (AP = {ap:.4f})",
                line={
                    "color": colors.get(name, SKY),
                    "width": 3.2 if is_sel else 1.8,
                    "dash": "solid" if is_sel else "dot",
                },
            )
        )
        # Operating point marker at frozen threshold
        preds = (scores >= thr).astype(int)
        tp = int(((preds == 1) & (y_true == 1)).sum())
        fp = int(((preds == 1) & (y_true == 0)).sum())
        fn = int(((preds == 0) & (y_true == 1)).sum())
        op_rec = tp / max(tp + fn, 1)
        op_prec = tp / max(tp + fp, 1)
        fig.add_trace(
            go.Scatter(
                x=[op_rec],
                y=[op_prec],
                mode="markers",
                name=f"{name} @ Threshold",
                marker={"color": colors.get(name, SKY), "size": 10 if is_sel else 7},
                showlegend=False,
            )
        )

    prevalence = float(y_true.mean())
    fig.add_hline(
        y=prevalence,
        line_dash="dash",
        line_color=MUTED_COLOR,
        annotation_text=f"Baseline Prevalence ({prevalence:.2%})",
        annotation_position="bottom right",
    )
    apply_plotly_dark_layout(fig, "Precision-Recall Curve (Frozen Test Split)", height=390)
    fig.update_xaxes(title="Recall", range=[0, 1.02])
    fig.update_yaxes(title="Precision", range=[0, 1.02])
    return fig


def make_confusion_matrix_figure(
    tn: int, fp: int, fn: int, tp: int, model_name: str
) -> go.Figure:
    """Build dark-theme 2x2 Confusion Matrix heatmap with counts and row percentages."""
    z = np.array([[tn, fp], [fn, tp]], dtype=int)
    row_sums = z.sum(axis=1, keepdims=True)
    text_labels = []
    for i in range(2):
        row_t = []
        for j in range(2):
            cnt = z[i, j]
            pct = 100.0 * cnt / max(int(row_sums[i, 0]), 1)
            tag = ["TN", "FP", "FN", "TP"][i * 2 + j]
            row_t.append(f"<b>{tag}: {cnt:,}</b><br>({pct:.1f}%)")
        text_labels.append(row_t)

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Pred Normal (0)", "Pred Failure (1)"],
            y=["Actual Normal (0)", "Actual Failure (1)"],
            text=text_labels,
            texttemplate="%{text}",
            textfont={"size": 14, "color": TEXT_COLOR},
            colorscale=[[0.0, "#1E293B"], [0.5, "#0369A1"], [1.0, "#38BDF8"]],
            showscale=False,
        )
    )
    apply_plotly_dark_layout(fig, f"Confusion Matrix — {model_name}", height=390)
    fig.update_yaxes(autorange="reversed")
    return fig


def make_sensor_attribution_figure(sensor_breakdown: list[dict[str, Any]]) -> go.Figure:
    """Horizontal bar chart of per-sensor reconstruction error contribution (%)."""
    sorted_items = sorted(sensor_breakdown, key=lambda x: x["contribution_pct"])
    labels = [SENSOR_SHORT_NAMES.get(x["sensor"], x["sensor"]) for x in sorted_items]
    pcts = [float(x["contribution_pct"]) for x in sorted_items]
    sq_errs = [float(x["squared_error"]) for x in sorted_items]

    fig = go.Figure(
        data=go.Bar(
            x=pcts,
            y=labels,
            orientation="h",
            marker_color=[ROSE if p >= 35 else (AMBER if p >= 15 else SKY) for p in pcts],
            text=[f"{p:.1f}% (MSE={e:.3f})" for p, e in zip(pcts, sq_errs)],
            textposition="auto",
        )
    )
    apply_plotly_dark_layout(fig, "Per-Sensor Reconstruction Error Contribution (%)", height=320)
    fig.update_xaxes(title="Share of Total Squared Error (%)", range=[0, 108])
    return fig
