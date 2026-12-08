"""Halaman 2: Evaluasi — PR curve, confusion matrix, perbandingan baseline, dan filter."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from src.config import FAILURE_MODE_COLUMNS, FAILURE_MODE_LABELS, METRICS_DIR, MODELS_DIR, PRODUCT_TYPES
from src.ui_data import (
    check_required_artifacts,
    load_csv_artifact,
    load_json_artifact,
    make_confusion_matrix_figure,
    make_pr_curve_figure,
)

MODEL_SCORE_COLS: dict[str, tuple[str, str, float]] = {}


def _compute_filtered_metrics(
    df_eval: pd.DataFrame, score_col: str, pred_col: str
) -> dict[str, float | int]:
    y_true = df_eval["Machine failure"].to_numpy(dtype=int)
    scores = df_eval[score_col].to_numpy(dtype=float)
    preds = df_eval[pred_col].to_numpy(dtype=int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    n_pos = int(tp + fn)
    n_neg = int(tn + fp)
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        float(2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
    fpr = float(fp / n_neg) if n_neg > 0 else 0.0
    ap = (
        float(average_precision_score(y_true, scores))
        if 0 < n_pos < len(y_true)
        else float("nan")
    )
    roc_auc = (
        float(roc_auc_score(y_true, scores))
        if 0 < n_pos < len(y_true)
        else float("nan")
    )
    return {
        "ap": ap,
        "roc_auc": roc_auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "support_total": int(len(y_true)),
        "support_failure": n_pos,
        "support_normal": n_neg,
    }


def render() -> None:
    missing = check_required_artifacts()
    if missing:
        st.error(
            "Tabel metrik atau prediksi evaluasi belum ditemukan. Jalankan `python -m src.train_eval`."
        )
        st.code("\n".join(missing))
        return

    comp_df = load_csv_artifact(str(METRICS_DIR / "model_comparison.csv"))
    type_df = load_csv_artifact(str(METRICS_DIR / "breakdown_by_type.csv"))
    mode_df = load_csv_artifact(str(METRICS_DIR / "breakdown_by_mode.csv"))
    ablation_df = load_csv_artifact(str(METRICS_DIR / "bottleneck_ablation.csv"))
    test_preds = load_csv_artifact(str(METRICS_DIR / "test_predictions.csv"))
    thr_cfg = load_json_artifact(str(MODELS_DIR / "threshold_config.json"))

    all_thrs = thr_cfg["all_model_thresholds"]
    model_cols = {
        "Deep Autoencoder": (
            "score_deep_autoencoder",
            "pred_deep_autoencoder",
            float(all_thrs["Deep Autoencoder"]["threshold"]),
        ),
        "Robust Z-Score": (
            "score_robust_z",
            "pred_robust_z",
            float(all_thrs["Robust Z-Score"]["threshold"]),
        ),
        "Isolation Forest": (
            "score_isolation_forest",
            "pred_isolation_forest",
            float(all_thrs["Isolation Forest"]["threshold"]),
        ),
    }

    st.title("Deep Autoencoder for Industrial Failure Detection")
    st.caption(
        "Evaluasi pada split test terkunci (UDI 8001–10000, n = 2.000, 39 failure) dengan "
        "threshold beku hasil kalibrasi validation (target FPR ≤ 5%)."
    )

    # Interactive filters
    f1, f2, f3 = st.columns(3)
    selected_model = f1.selectbox(
        "Model Evaluasi",
        options=["Deep Autoencoder", "Robust Z-Score", "Isolation Forest"],
        index=0,
    )
    selected_type = f2.selectbox(
        "Filter Tipe Produk",
        options=["Semua", *PRODUCT_TYPES],
        index=0,
    )
    selected_mode = f3.selectbox(
        "Filter Mode Kegagalan (vs Normal)",
        options=["Semua", *FAILURE_MODE_COLUMNS],
        index=0,
        help="Saat mode tertentu dipilih, evaluasi membandingkan baris failure mode tersebut terhadap seluruh baris normal di slice terpilih.",
    )

    df_eval = test_preds.copy()
    if selected_type != "Semua":
        df_eval = df_eval[df_eval["Type"] == selected_type]

    if selected_mode != "Semua":
        # Keep normal rows (Machine failure == 0) + failure rows carrying the chosen mode
        keep_mask = (df_eval["Machine failure"] == 0) | (df_eval[selected_mode] == 1)
        df_eval = df_eval[keep_mask]

    score_col, pred_col, frozen_thr = model_cols[selected_model]
    fm = _compute_filtered_metrics(df_eval, score_col, pred_col)

    if fm["support_failure"] == 0:
        st.warning(
            f"Slice filter (`Type={selected_type}`, `Mode={selected_mode}`) memiliki **0 baris failure** "
            f"(support normal = {fm['support_normal']:,}). Metrik AP, ROC-AUC, dan Recall tidak terdefinisi pada slice tanpa kasus positif."
        )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Average Precision (AP)",
        f"{fm['ap']:.4f}" if not np.isnan(fm["ap"]) else "N/A",
        f"Support: {fm['support_failure']}/{fm['support_total']:,}",
    )
    k2.metric(
        "ROC-AUC",
        f"{fm['roc_auc']:.4f}" if not np.isnan(fm["roc_auc"]) else "N/A",
        f"Threshold: {frozen_thr:.4f}",
    )
    k3.metric("Recall (Sensitivitas)", f"{fm['recall']:.2%}", f"TP={fm['tp']} | FN={fm['fn']}")
    k4.metric("Precision (PPV)", f"{fm['precision']:.2%}", f"F1 = {fm['f1']:.4f}")
    k5.metric("FPR Aktual Test", f"{fm['fpr']:.2%}", f"FP={fm['fp']} / {fm['support_normal']:,}")

    c_pr, c_cm = st.columns([1.2, 1.0])
    with c_pr:
        st.plotly_chart(
            make_pr_curve_figure(df_eval, model_cols, selected_model),
            width="stretch",
        )
    with c_cm:
        st.plotly_chart(
            make_confusion_matrix_figure(
                fm["tn"], fm["fp"], fm["fn"], fm["tp"], selected_model
            ),
            width="stretch",
        )

    st.subheader("Perbandingan Model Utama & Ablasi Fitur (Test Terkunci vs Validation)")
    main_models = ["Deep Autoencoder", "Robust Z-Score", "Isolation Forest"]
    show_ablation = st.checkbox("Tampilkan hasil ablasi Numeric-Only & Bottleneck (z=2,3,4)", value=False)

    comp_view = comp_df if show_ablation else comp_df[comp_df["model"].isin(main_models)]
    comp_disp = comp_view[
        [
            "model",
            "feature_budget",
            "split",
            "ap",
            "roc_auc",
            "threshold",
            "precision",
            "recall",
            "f1",
            "fpr",
            "tp",
            "fp",
            "fn",
            "support_failure",
        ]
    ].copy()
    for col_fmt in ["ap", "roc_auc", "threshold", "precision", "recall", "f1", "fpr"]:
        comp_disp[col_fmt] = comp_disp[col_fmt].map(lambda v: f"{v:.4f}")
    comp_disp = comp_disp.rename(
        columns={
            "model": "Model",
            "feature_budget": "Fitur",
            "split": "Split",
            "ap": "AP",
            "roc_auc": "AUC",
            "threshold": "Thr",
            "precision": "Prec",
            "recall": "Rec",
            "f1": "F1",
            "fpr": "FPR",
            "tp": "TP",
            "fp": "FP",
            "fn": "FN",
            "support_failure": "Fail",
        }
    )
    st.dataframe(comp_disp, width="stretch", hide_index=True)

    if show_ablation:
        st.markdown("**Ablasi Dimensi Bottleneck pada Validation (Pemilihan Arsitektur)**")
        st.dataframe(ablation_df.round(4), width="stretch", hide_index=True)

    st.subheader("Rincian Performa per Tipe Produk & Mode Kegagalan (Test Terkunci)")
    b1, b2 = st.columns(2)
    with b1:
        st.markdown("**Per Tipe Produk (`L`, `M`, `H`)**")
        t_sub = type_df[type_df["model"] == selected_model][
            ["Type", "support_total", "support_failure", "ap", "roc_auc", "recall", "precision", "fpr"]
        ].rename(
            columns={
                "support_total": "N",
                "support_failure": "Fail",
                "ap": "AP",
                "roc_auc": "AUC",
                "recall": "Rec",
                "precision": "Prec",
                "fpr": "FPR",
            }
        )
        st.dataframe(t_sub.round(3), width="stretch", hide_index=True)

    with b2:
        st.markdown("**Per Mode Kegagalan (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`)**")
        m_sub = mode_df[mode_df["model"] == selected_model][
            [
                "failure_mode",
                "support_mode_with_mf1",
                "detected_mode_mf1",
                "recall_on_mode_mf1",
                "mean_score_on_mode",
            ]
        ].copy()
        m_sub["Nama"] = m_sub["failure_mode"].map(FAILURE_MODE_LABELS)
        m_sub = m_sub[
            [
                "failure_mode",
                "Nama",
                "support_mode_with_mf1",
                "detected_mode_mf1",
                "recall_on_mode_mf1",
                "mean_score_on_mode",
            ]
        ].rename(
            columns={
                "failure_mode": "Mode",
                "support_mode_with_mf1": "N",
                "detected_mode_mf1": "Det",
                "recall_on_mode_mf1": "Rec",
                "mean_score_on_mode": "Score",
            }
        )
        st.dataframe(m_sub.round(3), width="stretch", hide_index=True)
