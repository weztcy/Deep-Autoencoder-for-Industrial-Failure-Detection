"""Halaman 3: Demo — Form sensor & tipe, preset contoh, inferensi checkpoint, dan galat per sensor."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import METRICS_DIR, NUMERIC_FEATURES, PRODUCT_TYPES, SENSOR_BOUNDS
from src.inference import predict_single_observation
from src.ui_data import (
    check_required_artifacts,
    get_cached_inference_bundle,
    load_csv_artifact,
    make_sensor_attribution_figure,
)


def _get_presets(test_preds: pd.DataFrame) -> dict[str, dict[str, object]]:
    """Build deterministic safe normal and anomaly presets from frozen test observations."""
    normal_rows = test_preds[
        (test_preds["Machine failure"] == 0) & (test_preds["pred_deep_autoencoder"] == 0)
    ].sort_values("score_deep_autoencoder")
    # Pick median normal observation
    norm_row = normal_rows.iloc[len(normal_rows) // 2]

    def _row_to_dict(r: pd.Series, label: str) -> dict[str, object]:
        d: dict[str, object] = {"Type": str(r["Type"]), "_label": label}
        for col in NUMERIC_FEATURES:
            d[col] = float(r[col])
        return d

    presets: dict[str, dict[str, object]] = {
        "normal": _row_to_dict(norm_row, f"Normal Test (UDI {int(norm_row['UDI'])})"),
    }

    for mode in ["PWF", "OSF", "TWF"]:
        sub = test_preds[
            (test_preds["Machine failure"] == 1)
            & (test_preds["pred_deep_autoencoder"] == 1)
            & (test_preds[mode] == 1)
        ].sort_values("score_deep_autoencoder", ascending=False)
        if not sub.empty:
            r = sub.iloc[0]
            presets[mode] = _row_to_dict(r, f"Anomali {mode} (UDI {int(r['UDI'])})")

    return presets


def _apply_preset(preset: dict[str, object]) -> None:
    st.session_state["demo_type"] = str(preset["Type"])
    for col in NUMERIC_FEATURES:
        st.session_state[f"demo_{col}"] = str(preset[col])
    st.session_state["demo_active_preset"] = str(preset.get("_label", "Custom"))


def render() -> None:
    missing = check_required_artifacts()
    if missing:
        st.error(
            "Checkpoint atau preprocessor belum ditemukan. Jalankan `python -m src.train_eval`."
        )
        st.code("\n".join(missing))
        return

    bundle = get_cached_inference_bundle()
    test_preds = load_csv_artifact(str(METRICS_DIR / "test_predictions.csv"))
    presets = _get_presets(test_preds)

    if "demo_type" not in st.session_state:
        _apply_preset(presets["normal"])

    st.title("Deep Autoencoder for Industrial Failure Detection")
    st.caption(
        "Demo inferensi langsung menggunakan checkpoint lokal `artifacts/models/best_autoencoder.pt` "
        "dan preprocessor `RobustScaler + Type conditioning` yang sama dengan pipeline evaluasi."
    )

    st.markdown("**Muat Contoh Observasi dari Split Test Terkunci:**")
    p_cols = st.columns(4)
    if p_cols[0].button("Contoh Normal (Aman)", width="stretch"):
        _apply_preset(presets["normal"])
        st.session_state["demo_last_result"] = predict_single_observation(
            bundle, presets["normal"]
        )
    if "PWF" in presets and p_cols[1].button("Anomali Power (PWF)", width="stretch"):
        _apply_preset(presets["PWF"])
        st.session_state["demo_last_result"] = predict_single_observation(
            bundle, presets["PWF"]
        )
    if "OSF" in presets and p_cols[2].button("Anomali Overstrain (OSF)", width="stretch"):
        _apply_preset(presets["OSF"])
        st.session_state["demo_last_result"] = predict_single_observation(
            bundle, presets["OSF"]
        )
    if "TWF" in presets and p_cols[3].button("Anomali Tool Wear (TWF)", width="stretch"):
        _apply_preset(presets["TWF"])
        st.session_state["demo_last_result"] = predict_single_observation(
            bundle, presets["TWF"]
        )

    st.divider()
    col_form, col_res = st.columns([1.0, 1.35])

    with col_form:
        st.subheader("Parameter Sensor & Tipe Produk")
        with st.form("sensor_demo_form"):
            selected_type = st.selectbox(
                "Tipe Kualitas Produk (`Type`)",
                options=PRODUCT_TYPES,
                index=PRODUCT_TYPES.index(st.session_state.get("demo_type", "L")),
                key="demo_type_select",
            )
            inputs_raw: dict[str, object] = {"Type": selected_type}
            for col in NUMERIC_FEATURES:
                lo, hi = SENSOR_BOUNDS[col]
                inputs_raw[col] = st.text_input(
                    f"{col} (batas: {lo:g}–{hi:g})",
                    value=st.session_state.get(f"demo_{col}", ""),
                    key=f"input_{col}",
                    max_chars=32,
                )

            submitted = st.form_submit_button(
                "Jalankan Deteksi Autoencoder",
                type="primary",
                width="stretch",
            )

        if submitted:
            st.session_state["demo_type"] = selected_type
            for col in NUMERIC_FEATURES:
                st.session_state[f"demo_{col}"] = inputs_raw[col]
            st.session_state["demo_active_preset"] = "Input Manual"
            try:
                res = predict_single_observation(bundle, inputs_raw, enforce_bounds=True)
                st.session_state["demo_last_result"] = res
                st.session_state.pop("demo_error", None)
            except ValueError as err:
                st.session_state["demo_error"] = str(err)

    with col_res:
        st.subheader("Hasil Inferensi & Kontribusi Galat")
        if "demo_error" in st.session_state:
            st.error(f"Validasi input gagal: {st.session_state['demo_error']}")

        if "demo_last_result" not in st.session_state:
            st.session_state["demo_last_result"] = predict_single_observation(
                bundle, presets["normal"], enforce_bounds=True
            )

        res = st.session_state["demo_last_result"]
        score = float(res["anomaly_score"])
        thr = float(res["threshold"])
        alarm = bool(res["alarm"])

        if alarm:
            st.error(
                f"STATUS: **{res['status_label']}** — Skor rekonstruksi ({score:.4f} MSE) "
                f"melampaui ambang batas ({thr:.4f} MSE)."
            )
        else:
            st.success(
                f"STATUS: **{res['status_label']}** — Skor rekonstruksi ({score:.4f} MSE) "
                f"berada di bawah ambang batas ({thr:.4f} MSE)."
            )

        m1, m2, m3 = st.columns(3)
        m1.metric("Skor Anomali (MSE)", f"{score:.4f}", f"Rasio {res['ratio_to_threshold']:.2f}× ambang")
        m2.metric("Ambang Kalibrasi (Val)", f"{thr:.4f}", "Target FPR ≤ 5%")
        m3.metric(
            "Margin vs Ambang",
            f"{res['margin_to_threshold']:+.4f}",
            f"{st.session_state.get('demo_active_preset', 'Preset')}",
        )

        st.plotly_chart(
            make_sensor_attribution_figure(res["sensor_breakdown"]),
            width="stretch",
        )

        bd_df = pd.DataFrame(res["sensor_breakdown"])[
            [
                "sensor",
                "observed",
                "reconstructed",
                "physical_diff",
                "squared_error",
                "contribution_pct",
            ]
        ].rename(
            columns={
                "sensor": "Sensor",
                "observed": "Input",
                "reconstructed": "Rekon",
                "physical_diff": "Selisih",
                "squared_error": "MSE",
                "contribution_pct": "Porsi %",
            }
        )
        st.dataframe(bd_df.round(3), width="stretch", hide_index=True)
