"""Central configuration, constants, paths, and schema definitions."""

from __future__ import annotations

from pathlib import Path
from typing import Final

# Project root resolved from src/config.py -> parent -> parent
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent

DATASET_DIR: Final[Path] = PROJECT_ROOT / "dataset"
RAW_DATASET_PATH: Final[Path] = DATASET_DIR / "ai4i2020.csv"
EXPECTED_DATASET_SHA256: Final[str] = (
    "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
)

ARTIFACTS_DIR: Final[Path] = PROJECT_ROOT / "artifacts"
PROCESSED_DIR: Final[Path] = ARTIFACTS_DIR / "processed"
MODELS_DIR: Final[Path] = ARTIFACTS_DIR / "models"
METRICS_DIR: Final[Path] = ARTIFACTS_DIR / "metrics"
VISUALIZATIONS_DIR: Final[Path] = PROJECT_ROOT / "figures"
SCREENSHOTS_DIR: Final[Path] = PROJECT_ROOT / "streamlit" / "screenshots"

# Columns in raw ai4i2020.csv
ID_COLUMNS: Final[list[str]] = ["UDI", "Product ID"]
NUMERIC_FEATURES: Final[list[str]] = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
CATEGORICAL_FEATURES: Final[list[str]] = ["Type"]
PRODUCT_TYPES: Final[list[str]] = ["L", "M", "H"]
TARGET_COLUMN: Final[str] = "Machine failure"
FAILURE_MODE_COLUMNS: Final[list[str]] = ["TWF", "HDF", "PWF", "OSF", "RNF"]

FAILURE_MODE_LABELS: Final[dict[str, str]] = {
    "TWF": "Tool Wear Failure",
    "HDF": "Heat Dissipation Failure",
    "PWF": "Power Failure",
    "OSF": "Overstrain Failure",
    "RNF": "Random Failure",
}

EXPECTED_RAW_COLUMNS: Final[list[str]] = (
    ID_COLUMNS
    + CATEGORICAL_FEATURES
    + NUMERIC_FEATURES
    + [TARGET_COLUMN]
    + FAILURE_MODE_COLUMNS
)

SENSOR_SHORT_NAMES: Final[dict[str, str]] = {
    "Air temperature [K]": "Air Temp [K]",
    "Process temperature [K]": "Process Temp [K]",
    "Rotational speed [rpm]": "Rot. Speed [rpm]",
    "Torque [Nm]": "Torque [Nm]",
    "Tool wear [min]": "Tool Wear [min]",
}

# Reasonable physical validation bounds for Streamlit interactive demo
SENSOR_BOUNDS: Final[dict[str, tuple[float, float]]] = {
    "Air temperature [K]": (250.0, 360.0),
    "Process temperature [K]": (260.0, 380.0),
    "Rotational speed [rpm]": (0.0, 5000.0),
    "Torque [Nm]": (0.0, 200.0),
    "Tool wear [min]": (0.0, 500.0),
}

# Reproducibility & experimental protocol defaults
RANDOM_SEED: Final[int] = 42
TARGET_FPR_LIMIT: Final[float] = 0.05

# Sequential UDI block split fractions (frozen before test evaluation)
SPLIT_RATIOS: Final[dict[str, float]] = {
    "train": 0.60,
    "val": 0.20,
    "test": 0.20,
}

# Deep Autoencoder architecture & training defaults
AE_DEFAULT_CONFIG: Final[dict[str, object]] = {
    "hidden_dims": [32, 16],
    "bottleneck_dim": 3,
    "dropout": 0.05,
    "batch_size": 128,
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "max_epochs": 150,
    "early_stopping_patience": 15,
    "min_delta": 1e-5,
}
