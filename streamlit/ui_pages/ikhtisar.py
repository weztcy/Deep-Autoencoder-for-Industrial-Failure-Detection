"""Halaman 1: Ikhtisar — Sensor, tipe produk, sumber sintetis, dan komposisi blok."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import METRICS_DIR, PROCESSED_DIR, PRODUCT_TYPES
from src.ui_data import (
    AMBER,
    EMERALD,
    ROSE,
    SKY,
    apply_plotly_dark_layout,
    check_required_artifacts,
    load_csv_artifact,
    load_json_artifact,
)


def render() -> None:
    missing = check_required_artifacts()
    if missing:
        st.error(
            "Artefak data atau model belum tersedia. Jalankan perintah berikut dari root proyek:\n\n"
            "`python -m src.data_prep` lalu `python -m src.train_eval`"
        )
        st.code("\n".join(missing))
        return

    eda = load_json_artifact(str(PROCESSED_DIR / "eda_summary.json"))
    manifest = load_json_artifact(str(PROCESSED_DIR / "split_manifest.json"))
    shift_df = load_csv_artifact(str(PROCESSED_DIR / "distribution_shift.csv"))
    incons_df = load_csv_artifact(str(PROCESSED_DIR / "audit_inconsistencies.csv"))
    run_meta = load_json_artifact(str(METRICS_DIR / "run_metadata.json"))
    history_df = load_csv_artifact(str(METRICS_DIR / "training_history.csv"))

    st.title("Deep Autoencoder for Industrial Failure Detection")
    st.caption(
        "Ikhtisar dataset sintetis UCI AI4I 2020 Predictive Maintenance, fitur sensor, "
        "distribusi tipe produk, audit inkonsistensi label, dan protokol split blok berurutan UDI."
    )

    # Top KPI summary
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Observasi", f"{eda['row_count_raw']:,}", "0 missing | 0 duplikat")
    c2.metric(
        "Normal vs Failure",
        f"{eda['failure_mode_audit']['total_normal']:,} / {eda['failure_mode_audit']['total_machine_failures']}",
        f"Failure rate {eda['failure_mode_audit']['failure_rate']:.2%}",
    )
    c3.metric(
        "Data Latih Normal",
        f"{manifest['splits']['train']['normal']:,}",
        f"UDI {manifest['splits']['train']['udi_min']}–{manifest['splits']['train']['udi_max']}",
    )
    c4.metric(
        "Bottleneck Autoencoder",
        f"z = {run_meta['ae_hyperparameters']['bottleneck_dim']}",
        f"Best Epoch {run_meta['ae_training_info']['best_epoch']} ({run_meta['device'].upper()})",
    )

    st.info(
        "**Sumber & Lisensi Dataset**: UCI AI4I 2020 Predictive Maintenance "
        "(Stephan Matzka, 2020 · DOI `10.24432/C5HS5C` · Lisensi **CC BY 4.0** · **10.000 observasi sintetis**). "
        f"SHA-256 terverifikasi: `{eda['sha256_verified']}`. "
        "**Batasan penggunaan**: mendeteksi anomali kondisi kegagalan pada saat pengukuran; "
        "penyebab akar mekanis, waktu hingga kegagalan berikutnya (*time-to-failure*), dan performa lapangan nyata memerlukan data tambahan."
    )

    st.subheader("1. Komposisi Blok Berurutan (Proksi Urutan UDI)")
    col_chart, col_table = st.columns([1.05, 1.15])

    splits_order = ["train", "val", "test"]
    split_rows = []
    for s in splits_order:
        info = manifest["splits"][s]
        split_rows.append(
            {
                "Blok": s.upper(),
                "UDI": f"{info['udi_min']}–{info['udi_max']}",
                "Baris": info["rows"],
                "Normal": info["normal"],
                "Fail": info["failure"],
                "Rate": f"{info['failure_rate']:.2%}",
                "L / M / H": f"{info['type_counts'].get('L', 0)}/{info['type_counts'].get('M', 0)}/{info['type_counts'].get('H', 0)}",
            }
        )

    with col_chart:
        fig_split = go.Figure()
        fig_split.add_trace(
            go.Bar(
                name="Normal (Label = 0)",
                x=[r["Blok"] for r in split_rows],
                y=[r["Normal"] for r in split_rows],
                marker_color=SKY,
                text=[f"{r['Normal']:,}" for r in split_rows],
                textposition="auto",
            )
        )
        fig_split.add_trace(
            go.Bar(
                name="Machine Failure (Label = 1)",
                x=[r["Blok"] for r in split_rows],
                y=[r["Fail"] for r in split_rows],
                marker_color=ROSE,
                text=[f"{r['Fail']:,} ({r['Rate']})" for r in split_rows],
                textposition="outside",
            )
        )
        fig_split.update_layout(barmode="group")
        apply_plotly_dark_layout(
            fig_split, "Jumlah Normal vs Failure pada Blok UDI (Tanpa Oversampling)", height=360
        )
        fig_split.update_yaxes(title="Jumlah Observasi (baris)", range=[0, 6800])
        st.plotly_chart(fig_split, width="stretch")

    with col_table:
        st.dataframe(pd.DataFrame(split_rows), width="stretch", hide_index=True)
        st.markdown(
            """
            - **Pencegahan Leakage**: Scaler (`RobustScaler`) dan encoding `Type` hanya di-fit pada **5.745 baris normal** di blok `TRAIN`.
            - **Fitur yang Dikeluarkan**: `UDI`, `Product ID`, serta indikator mode `TWF`, `HDF`, `PWF`, `OSF`, `RNF` (disimpan hanya untuk audit evaluasi).
            - **Pergeseran Distribusi (Drift)**: `Air temperature [K]` turun pada blok `TEST` (SMD = −0.82 vs `TRAIN`), sehingga mode *Heat Dissipation Failure* (`HDF`) tidak muncul pada blok `TEST`.
            """
        )

    st.subheader("2. Fitur Sensor Numerik & Distribusi Tipe Produk")
    c_sens, c_type = st.columns([1.45, 1.0])

    with c_sens:
        sensor_rows = []
        for name, stats_d in eda["sensor_stats"].items():
            sensor_rows.append(
                {
                    "Sensor": name,
                    "Min": round(stats_d["min"], 2),
                    "Median": round(stats_d["median"], 2),
                    "Mean": round(stats_d["mean"], 2),
                    "Max": round(stats_d["max"], 2),
                    "IQR": round(stats_d["iqr"], 2),
                }
            )
        st.dataframe(pd.DataFrame(sensor_rows), width="stretch", hide_index=True)

    with c_type:
        type_rows = []
        for t in PRODUCT_TYPES:
            td = eda["type_distribution"][t]
            desc = {"L": "Low (60%)", "M": "Medium (30%)", "H": "High (10%)"}[t]
            type_rows.append(
                {
                    "Type": f"{t} — {desc}",
                    "Jumlah": td["count"],
                    "Failure": td["failures"],
                    "Rate": f"{td['failure_rate']:.2%}",
                }
            )
        st.dataframe(pd.DataFrame(type_rows), width="stretch", hide_index=True)

    st.subheader("3. Kurva Pelatihan Autoencoder & Audit Inkonsistensi Label")
    c_loss, c_audit = st.columns([1.0, 1.15])

    with c_loss:
        fig_loss = go.Figure()
        fig_loss.add_trace(
            go.Scatter(
                x=history_df["epoch"],
                y=history_df["train_normal_mse"],
                mode="lines+markers",
                name="Train Normal MSE",
                line={"color": SKY, "width": 2.4},
            )
        )
        fig_loss.add_trace(
            go.Scatter(
                x=history_df["epoch"],
                y=history_df["val_normal_mse"],
                mode="lines+markers",
                name="Validation Normal MSE",
                line={"color": AMBER, "width": 2.4},
            )
        )
        best_ep = int(run_meta["ae_training_info"]["best_epoch"])
        fig_loss.add_vline(
            x=best_ep,
            line_dash="dash",
            line_color=EMERALD,
            annotation_text=f"Best Epoch = {best_ep}",
            annotation_position="top right",
        )
        apply_plotly_dark_layout(fig_loss, "Kurva Loss Rekonstruksi Normal (MSE)", height=340)
        fig_loss.update_xaxes(title="Epoch")
        fig_loss.update_yaxes(title="MSE (Scaled Sensors)")
        st.plotly_chart(fig_loss, width="stretch")

    with c_audit:
        fm = eda["failure_mode_audit"]
        st.markdown(
            f"""
            **Audit `Machine failure` vs Indikator Mode (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`)**
            - Total `Machine failure = 1`: **{fm['total_machine_failures']}** | Baris multi-mode (`>1` mode): **{fm['multi_mode_rows']}**
            - Total baris tidak konsisten: **{fm['inconsistent_row_count']}** (disimpan di `audit_inconsistencies.csv`):
              - **18 baris** memiliki `RNF = 1` (*Random Failure*) tetapi `Machine failure = 0`.
              - **9 baris** memiliki `Machine failure = 1` tetapi kelima indikator mode bernilai `0`.
            """
        )
        shift_disp = shift_df[
            [
                "feature",
                "train_normal_mean",
                "val_normal_mean",
                "test_normal_mean",
                "test_smd",
            ]
        ].rename(
            columns={
                "feature": "Sensor",
                "train_normal_mean": "Train Mean",
                "val_normal_mean": "Val Mean",
                "test_normal_mean": "Test Mean",
                "test_smd": "Test SMD",
            }
        )
        st.dataframe(shift_disp.round(2), width="stretch", hide_index=True)
