"""Preprocessing and feature encoding fitted exclusively on normal train data."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.config import NUMERIC_FEATURES, PRODUCT_TYPES


@dataclass
class IndustrialPreprocessor:
    """Fits numeric scaling and Type one-hot encoding strictly on normal train rows."""

    numeric_features: list[str] = field(default_factory=lambda: list(NUMERIC_FEATURES))
    product_types: list[str] = field(default_factory=lambda: list(PRODUCT_TYPES))
    scaler: RobustScaler = field(default_factory=RobustScaler)
    encoder: OneHotEncoder = field(
        default_factory=lambda: OneHotEncoder(
            categories=[list(PRODUCT_TYPES)],
            sparse_output=False,
            handle_unknown="error",
        )
    )
    medians_: np.ndarray | None = None
    mads_: np.ndarray | None = None
    is_fitted_: bool = False

    def fit(self, normal_train_df: pd.DataFrame) -> "IndustrialPreprocessor":
        """Fit scaler, encoder, and robust median/MAD statistics on normal train rows."""
        if normal_train_df.empty:
            raise ValueError("Cannot fit preprocessor on an empty dataframe.")

        x_num = normal_train_df[self.numeric_features].to_numpy(dtype=np.float64)
        self.scaler.fit(x_num)

        type_col = normal_train_df[["Type"]].astype(str)
        self.encoder.fit(type_col)

        # Robust location/scale (median and consistency-scaled MAD) for Robust Z-Score baseline
        medians = np.median(x_num, axis=0)
        abs_dev = np.abs(x_num - medians)
        raw_mad = np.median(abs_dev, axis=0)
        # Normal-consistency factor 1.4826; fallback to IQR/1.349 or 1.0 if MAD == 0
        scaled_mad = 1.4826 * raw_mad
        zero_mask = scaled_mad <= 1e-8
        if np.any(zero_mask):
            iqr = np.percentile(x_num, 75, axis=0) - np.percentile(x_num, 25, axis=0)
            scaled_mad = np.where(zero_mask, np.where(iqr > 1e-8, iqr / 1.349, 1.0), scaled_mad)

        self.medians_ = medians
        self.mads_ = scaled_mad
        self.is_fitted_ = True
        return self

    def _check_fitted(self) -> None:
        if not self.is_fitted_:
            raise RuntimeError("IndustrialPreprocessor must be fitted before transforming.")

    def transform_numeric(self, df: pd.DataFrame) -> np.ndarray:
        """Transform numeric sensors using fitted RobustScaler."""
        self._check_fitted()
        x_num = df[self.numeric_features].to_numpy(dtype=np.float32)
        return self.scaler.transform(x_num).astype(np.float32)

    def inverse_transform_numeric(self, x_scaled: np.ndarray) -> np.ndarray:
        """Map scaled numeric sensors back to original physical units."""
        self._check_fitted()
        return self.scaler.inverse_transform(x_scaled).astype(np.float32)

    def transform_type(self, df: pd.DataFrame) -> np.ndarray:
        """One-hot encode Type column into canonical [L, M, H] indicators."""
        self._check_fitted()
        type_col = df[["Type"]].astype(str)
        return self.encoder.transform(type_col).astype(np.float32)

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (x_numeric_scaled, x_type_onehot, x_combined)."""
        x_num = self.transform_numeric(df)
        x_type = self.transform_type(df)
        x_all = np.hstack([x_num, x_type]).astype(np.float32)
        return x_num, x_type, x_all

    def compute_robust_z_matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Compute per-sensor robust z-scores using normal-train median and MAD."""
        self._check_fitted()
        assert self.medians_ is not None and self.mads_ is not None
        x_num = df[self.numeric_features].to_numpy(dtype=np.float64)
        return ((x_num - self.medians_) / self.mads_).astype(np.float32)

    def to_schema_dict(self) -> dict[str, Any]:
        """Export human-readable feature & scaler schema."""
        self._check_fitted()
        assert self.medians_ is not None and self.mads_ is not None
        return {
            "numeric_features": self.numeric_features,
            "categorical_feature": "Type",
            "product_types_order": self.product_types,
            "combined_feature_names": [
                *self.numeric_features,
                *[f"Type_{t}" for t in self.product_types],
            ],
            "scaler": "RobustScaler",
            "scaler_center_": [float(v) for v in self.scaler.center_],
            "scaler_scale_": [float(v) for v in self.scaler.scale_],
            "robust_z_medians_": [float(v) for v in self.medians_],
            "robust_z_mads_": [float(v) for v in self.mads_],
        }

    def save(self, model_dir: Path) -> Path:
        """Persist preprocessor joblib and JSON schema."""
        self._check_fitted()
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib_path = model_dir / "preprocessor.joblib"
        joblib.dump(self, joblib_path)
        schema_path = model_dir / "feature_schema.json"
        with schema_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_schema_dict(), f, indent=2)
        return joblib_path

    @classmethod
    def load(cls, joblib_path: Path) -> "IndustrialPreprocessor":
        """Load a previously saved IndustrialPreprocessor."""
        if not joblib_path.exists():
            raise FileNotFoundError(f"Preprocessor artifact not found: {joblib_path}")
        obj = joblib.load(joblib_path)
        if not isinstance(obj, cls):
            raise TypeError(f"Unexpected artifact type in {joblib_path}: {type(obj)}")
        return obj
