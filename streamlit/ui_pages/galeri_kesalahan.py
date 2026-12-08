"""Halaman 4: Galeri Kesalahan — False alarm (FP) dan failure terlewat (FN) dengan filter & unduhan."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import FAILURE_MODE_COLUMNS, METRICS_DIR, MODELS_DIR, NUMERIC_FEATURES, PRODUCT_TYPES
from src.ui_data import (
    check_required_artifacts,
    load_csv_artifact,
    load_json_artifact,
    make_sensor_attribution_figure,
)


def render() -> None:
    missing = check_required_artifacts()
    if missing:
        st.error(
            "Prediksi evaluasi belum ditemukan. Jalankan `python -m src.train_eval` terlebih dahulu."
        )
        st.code("\n".join(missing))
        return

    test_preds = load_csv_artifact(str(METRICS_DIR / "test_predictions.csv"))
    thr_cfg = load_json_artifact(str(MODELS_DIR / "threshold_config.json"))

    model_map = {
        "Deep Autoencoder": ("score_deep_autoencoder", "pred_deep_autoencoder"),
        "Robust Z-Score": ("score_robust_z", "pred_robust_z"),
        "Isolation Forest": ("score_isolation_forest", "pred_isolation_forest"),
    }

    st.title("Deep Autoencoder for Industrial Failure Detection")
    st.caption(
        "Galeri kesalahan pada split test terkunci (UDI 8001–10000): mengaudit "
        "False Alarm (False Positive) dan Failure Terlewat (False Negative)."
    )

    f1, f2, f3, f4 = st.columns(4)
    sel_model = f1.selectbox("Model", options=list(model_map.keys()), index=0)
    sel_err_kind = f2.selectbox(
        "Jenis Kesalahan",
        options=[
            "Semua Kesalahan (FP + FN)",
            "False Alarm (FP)",
            "Failure Terlewat (FN)",
        ],
        index=0,
    )
    sel_type = f3.selectbox("Tipe Produk", options=["Semua", *PRODUCT_TYPES], index=0)
    sel_mode = f4.selectbox(
        "Mode Kegagalan", options=["Semua", *FAILURE_MODE_COLUMNS], index=0
    )

    score_col, pred_col = model_map[sel_model]
    thr = float(thr_cfg["all_model_thresholds"][sel_model]["threshold"])

    df = test_preds.copy()
    is_fp = (df["Machine failure"] == 0) & (df[pred_col] == 1)
    is_fn = (df["Machine failure"] == 1) & (df[pred_col] == 0)
    df["error_type"] = "Correct"
    df.loc[is_fp, "error_type"] = "False Alarm (FP)"
    df.loc[is_fn, "error_type"] = "Failure Terlewat (FN)"

    if sel_err_kind == "False Alarm (FP)":
        df_err = df[is_fp].copy()
    elif sel_err_kind == "Failure Terlewat (FN)":
        df_err = df[is_fn].copy()
    else:
        df_err = df[is_fp | is_fn].copy()

    if sel_type != "Semua":
        df_err = df_err[df_err["Type"] == sel_type]
    if sel_mode != "Semua":
        df_err = df_err[df_err[sel_mode] == 1]

    df_err = df_err.sort_values(score_col, ascending=False).reset_index(drop=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Kesalahan Terfilter", f"{len(df_err):,}", f"Model: {sel_model}")
    c2.metric("False Alarm (FP)", f"{int((df_err['error_type'] == 'False Alarm (FP)').sum()):,}", f"Threshold = {thr:.4f}")
    c3.metric("Failure Terlewat (FN)", f"{int((df_err['error_type'] == 'Failure Terlewat (FN)').sum()):,}", "Dari 39 failure test")

    csv_bytes = df_err.to_csv(index=False, encoding="utf-8").encode("utf-8")
    c4.download_button(
        label=f"Unduh CSV Terfilter ({len(df_err)} baris)",
        data=csv_bytes,
        file_name=f"error_gallery_{sel_model.lower().replace(' ', '_')}.csv",
        mime="text/csv",
        width="stretch",
    )

    if df_err.empty:
        st.info("Tidak ada baris kesalahan yang cocok dengan kombinasi filter saat ini.")
        return

    # Paginated clean table to prevent tall/wide overflow
    page_size = 15
    total_pages = max((len(df_err) - 1) // page_size + 1, 1)
    page_num = st.number_input(
        f"Halaman Tabel (1–{total_pages}, maks {page_size} baris/halaman)",
        min_value=1,
        max_value=total_pages,
        value=1,
        step=1,
    )
    start_idx = (page_num - 1) * page_size
    page_df = df_err.iloc[start_idx : start_idx + page_size].copy()

    page_df["Modes"] = page_df.apply(
        lambda r: ", ".join([m for m in FAILURE_MODE_COLUMNS if int(r[m]) == 1]) or "None",
        axis=1,
    )
    compact_df = page_df[
        [
            "UDI",
            "Product ID",
            "Type",
            "error_type",
            "Modes",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
            score_col,
        ]
    ].rename(
        columns={
            "Product ID": "ID",
            "error_type": "Kategori",
            "Air temperature [K]": "Air [K]",
            "Process temperature [K]": "Proc [K]",
            "Rotational speed [rpm]": "RPM",
            "Torque [Nm]": "Torq [Nm]",
            "Tool wear [min]": "Wear [m]",
            score_col: "Score",
        }
    )
    st.dataframe(compact_df.round(4), width="stretch", hide_index=True)

    st.subheader("Inspeksi Galat Per Sensor untuk Kasus Terpilih (Deep Autoencoder)")
    udi_options = page_df["UDI"].tolist()
    chosen_udi = st.selectbox("Pilih UDI dari halaman tabel di atas", options=udi_options)
    row = df_err[df_err["UDI"] == chosen_udi].iloc[0]

    breakdown = []
    for col in NUMERIC_FEATURES:
        slug = col.split("[")[0].strip().lower().replace(" ", "_")
        obs_v = float(row[col])
        rec_v = float(row[f"recon_{slug}"])
        breakdown.append(
            {
                "sensor": col,
                "observed": obs_v,
                "reconstructed": rec_v,
                "physical_diff": obs_v - rec_v,
                "squared_error": float(row[f"sq_err_{slug}"]),
                "contribution_pct": float(row[f"pct_err_{slug}"]),
            }
        )

    i1, i2 = st.columns([1.15, 1.0])
    with i1:
        st.plotly_chart(make_sensor_attribution_figure(breakdown), width="stretch")
    with i2:
        st.markdown(
            f"""
            - **UDI**: `{int(row['UDI'])}` | **Product ID**: `{row['Product ID']}` | **Type**: `{row['Type']}`
            - **Kategori**: `{row['error_type']}` | **Actual Failure**: `{int(row['Machine failure'])}`
            - **Mode Aktif**: `{', '.join([m for m in FAILURE_MODE_COLUMNS if int(row[m]) == 1]) or 'None'}`
            - **Skor Deep Autoencoder**: `{float(row['score_deep_autoencoder']):.4f}` (Ambang: `{float(thr_cfg['threshold']):.4f}`)
            """
        )
        st.dataframe(
            pd.DataFrame(breakdown)[
                ["sensor", "observed", "reconstructed", "squared_error", "contribution_pct"]
            ]
            .rename(
                columns={
                    "sensor": "Sensor",
                    "observed": "Input",
                    "reconstructed": "Rekon",
                    "squared_error": "MSE",
                    "contribution_pct": "Porsi %",
                }
            )
            .round(3),
            width="stretch",
            hide_index=True,
        )
