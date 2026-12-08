"""Shared checkpoint inference and input validation for CLI, tests, and Streamlit Demo."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.config import (
    MODELS_DIR,
    NUMERIC_FEATURES,
    PRODUCT_TYPES,
    SENSOR_BOUNDS,
)
from src.features import IndustrialPreprocessor
from src.models import ConditionalDeepAutoencoder


@dataclass
class InferenceBundle:
    """Loaded checkpoint, preprocessor, and calibrated threshold."""

    model: ConditionalDeepAutoencoder
    preprocessor: IndustrialPreprocessor
    threshold: float
    threshold_config: dict[str, Any]
    device: torch.device


def load_inference_bundle(
    models_dir: Path = MODELS_DIR,
    device: str = "cpu",
) -> InferenceBundle:
    """Load saved Deep Autoencoder checkpoint, preprocessor, and threshold config."""
    ckpt_path = models_dir / "best_autoencoder.pt"
    prep_path = models_dir / "preprocessor.joblib"
    thr_path = models_dir / "threshold_config.json"

    for p in (ckpt_path, prep_path, thr_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Required model artifact missing: {p}. "
                "Run `python -m src.train_eval` first."
            )

    torch_device = torch.device(device)
    checkpoint = torch.load(ckpt_path, map_location=torch_device, weights_only=True)
    arch = checkpoint["architecture"]
    model = ConditionalDeepAutoencoder(
        num_dim=int(arch["num_dim"]),
        cond_dim=int(arch["cond_dim"]),
        hidden_dims=list(arch["hidden_dims"]),
        bottleneck_dim=int(arch["bottleneck_dim"]),
        dropout=float(arch["dropout"]),
    ).to(torch_device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    preprocessor = IndustrialPreprocessor.load(prep_path)
    with thr_path.open("r", encoding="utf-8") as f:
        threshold_config = json.load(f)

    return InferenceBundle(
        model=model,
        preprocessor=preprocessor,
        threshold=float(threshold_config["threshold"]),
        threshold_config=threshold_config,
        device=torch_device,
    )


def validate_observation_input(
    payload: dict[str, Any],
    enforce_bounds: bool = True,
) -> tuple[dict[str, Any], list[str]]:
    """Validate single sensor observation input for missing, NaN/Inf, type, and physical bounds."""
    if not isinstance(payload, dict):
        raise ValueError("Input observation must be a dictionary.")

    cleaned: dict[str, Any] = {}
    warnings: list[str] = []

    raw_type = payload.get("Type")
    if raw_type is None or str(raw_type).strip() == "":
        raise ValueError("Product 'Type' cannot be empty; expected one of L, M, H.")
    t_str = str(raw_type).strip().upper()
    if len(t_str) > 10:
        raise ValueError("Product 'Type' value is too long.")
    if t_str not in PRODUCT_TYPES:
        raise ValueError(f"Invalid Product 'Type': {t_str!r}. Must be one of {PRODUCT_TYPES}.")
    cleaned["Type"] = t_str

    for col in NUMERIC_FEATURES:
        if col not in payload or payload[col] is None or str(payload[col]).strip() == "":
            raise ValueError(f"Missing required sensor value for '{col}'.")
        raw_val = payload[col]
        if isinstance(raw_val, str) and len(raw_val.strip()) > 32:
            raise ValueError(f"Input string for '{col}' exceeds maximum length (32 chars).")
        try:
            val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric value for '{col}': {raw_val!r}") from exc

        if not math.isfinite(val):
            raise ValueError(f"Sensor '{col}' must be finite (got {val}).")

        lo, hi = SENSOR_BOUNDS[col]
        if val < lo or val > hi:
            msg = f"Sensor '{col}' value {val:.3f} is outside operational bounds [{lo}, {hi}]."
            if enforce_bounds:
                raise ValueError(msg)
            warnings.append(msg)

        cleaned[col] = val

    return cleaned, warnings


def predict_single_observation(
    bundle: InferenceBundle,
    payload: dict[str, Any],
    enforce_bounds: bool = True,
) -> dict[str, Any]:
    """Run Deep Autoencoder inference on a single validated observation."""
    cleaned, warnings = validate_observation_input(payload, enforce_bounds=enforce_bounds)
    df = pd.DataFrame([cleaned])

    x_num, x_type, _ = bundle.preprocessor.transform(df)
    x_num_t = torch.from_numpy(x_num).to(bundle.device)
    x_type_t = torch.from_numpy(x_type).to(bundle.device)

    scores, sq_err, recon_scaled = bundle.model.reconstruction_errors(x_num_t, x_type_t)
    recon_phys = bundle.preprocessor.inverse_transform_numeric(recon_scaled)

    score = float(scores[0])
    threshold = float(bundle.threshold)
    alarm = bool(score >= threshold)
    ratio_to_threshold = float(score / max(threshold, 1e-12))

    sensor_sq_errs = sq_err[0]
    total_sq_err = float(max(np.sum(sensor_sq_errs), 1e-12))

    sensor_breakdown: list[dict[str, Any]] = []
    for idx, col in enumerate(NUMERIC_FEATURES):
        obs_val = float(cleaned[col])
        rec_val = float(recon_phys[0, idx])
        sq_e = float(sensor_sq_errs[idx])
        pct = float(100.0 * sq_e / total_sq_err)
        sensor_breakdown.append(
            {
                "sensor": col,
                "observed": obs_val,
                "reconstructed": rec_val,
                "physical_diff": obs_val - rec_val,
                "scaled_input": float(x_num[0, idx]),
                "scaled_reconstructed": float(recon_scaled[0, idx]),
                "squared_error": sq_e,
                "contribution_pct": pct,
            }
        )

    sensor_breakdown.sort(key=lambda r: r["squared_error"], reverse=True)
    return {
        "input": cleaned,
        "warnings": warnings,
        "anomaly_score": score,
        "threshold": threshold,
        "alarm": alarm,
        "status_label": "ALARM: ANOMALY / FAILURE RISK" if alarm else "NORMAL",
        "margin_to_threshold": float(score - threshold),
        "ratio_to_threshold": ratio_to_threshold,
        "sensor_breakdown": sensor_breakdown,
    }
