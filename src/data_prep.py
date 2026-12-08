"""Data loading, SHA-256 verification, EDA audit, and sequential UDI splitting."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    CATEGORICAL_FEATURES,
    EXPECTED_DATASET_SHA256,
    EXPECTED_RAW_COLUMNS,
    FAILURE_MODE_COLUMNS,
    FAILURE_MODE_LABELS,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    PRODUCT_TYPES,
    RAW_DATASET_PATH,
    SPLIT_RATIOS,
    TARGET_COLUMN,
)


def compute_sha256(file_path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 checksum of a file."""
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def load_and_validate_raw_csv(
    csv_path: Path = RAW_DATASET_PATH,
    expected_sha256: str | None = EXPECTED_DATASET_SHA256,
) -> tuple[pd.DataFrame, str]:
    """Read raw CSV with UTF-8 encoding and validate schema and checksum."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw dataset missing at {csv_path}")

    actual_sha256 = compute_sha256(csv_path)
    if expected_sha256 is not None and actual_sha256 != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for {csv_path}: expected {expected_sha256}, got {actual_sha256}"
        )

    try:
        df = pd.read_csv(csv_path, encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"UTF-8 decoding failed for {csv_path}: {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV {csv_path}: {exc}") from exc

    if df.empty:
        raise ValueError(f"Dataset at {csv_path} is empty.")

    missing_cols = [c for c in EXPECTED_RAW_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    # Validate numeric types
    for col in ["UDI", *NUMERIC_FEATURES, TARGET_COLUMN, *FAILURE_MODE_COLUMNS]:
        df[col] = pd.to_numeric(df[col], errors="raise")

    # Validate Type values
    df["Type"] = df["Type"].astype(str).str.strip()
    invalid_types = set(df["Type"].unique()) - set(PRODUCT_TYPES)
    if invalid_types:
        raise ValueError(f"Unexpected Type values found: {sorted(invalid_types)}")

    # Validate binary target & mode indicators
    for col in [TARGET_COLUMN, *FAILURE_MODE_COLUMNS]:
        unique_vals = set(df[col].unique())
        if not unique_vals.issubset({0, 1}):
            raise ValueError(f"Column {col} contains non-binary values: {unique_vals}")

    return df, actual_sha256


def audit_failure_modes(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Profile differences between Machine failure and individual mode indicators."""
    mode_sum = df[FAILURE_MODE_COLUMNS].sum(axis=1)
    any_mode = (mode_sum > 0).astype(int)
    mf = df[TARGET_COLUMN].astype(int)

    # Discrepancy rows:
    # 1) Machine failure == 0 but any_mode == 1 (e.g., RNF=1 without machine failure)
    # 2) Machine failure == 1 but any_mode == 0 (unspecified failure mode)
    discrepancy_mask = mf != any_mode
    inconsistent_df = df.loc[discrepancy_mask].copy()
    inconsistent_df["mode_sum"] = mode_sum.loc[discrepancy_mask]
    inconsistent_df["discrepancy_type"] = np.where(
        (mf.loc[discrepancy_mask] == 0) & (any_mode.loc[discrepancy_mask] == 1),
        "mode_flag_without_machine_failure",
        "machine_failure_without_mode_flag",
    )

    mode_counts = {col: int(df[col].sum()) for col in FAILURE_MODE_COLUMNS}
    mode_with_mf = {
        col: int(((df[col] == 1) & (df[TARGET_COLUMN] == 1)).sum())
        for col in FAILURE_MODE_COLUMNS
    }
    mode_without_mf = {
        col: int(((df[col] == 1) & (df[TARGET_COLUMN] == 0)).sum())
        for col in FAILURE_MODE_COLUMNS
    }
    multi_mode_rows = int((mode_sum > 1).sum())

    summary = {
        "total_machine_failures": int(mf.sum()),
        "total_normal": int((mf == 0).sum()),
        "failure_rate": float(mf.mean()),
        "mode_counts": mode_counts,
        "mode_counts_with_machine_failure_1": mode_with_mf,
        "mode_counts_with_machine_failure_0": mode_without_mf,
        "multi_mode_rows": multi_mode_rows,
        "inconsistent_row_count": int(discrepancy_mask.sum()),
        "mode_flag_without_machine_failure_count": int(
            ((mf == 0) & (any_mode == 1)).sum()
        ),
        "machine_failure_without_mode_flag_count": int(
            ((mf == 1) & (any_mode == 0)).sum()
        ),
    }
    return inconsistent_df, summary


def audit_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    """Check exact duplicates, ID uniqueness, and sensor+Type feature duplicates."""
    feature_cols = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    exact_dups = int(df.duplicated().sum())
    udi_dups = int(df["UDI"].duplicated().sum())
    pid_dups = int(df["Product ID"].duplicated().sum())
    feature_dups = int(df.duplicated(subset=feature_cols, keep="first").sum())
    feature_label_dups = int(
        df.duplicated(subset=[*feature_cols, TARGET_COLUMN], keep="first").sum()
    )
    return {
        "exact_row_duplicates": exact_dups,
        "udi_duplicates": udi_dups,
        "product_id_duplicates": pid_dups,
        "feature_only_duplicates_count": feature_dups,
        "feature_plus_label_duplicates_count": feature_label_dups,
        "note": (
            "All rows are kept intact to preserve UDI sequence; "
            "feature-level duplicates are monitored across sequential splits."
        ),
    }


def make_sequential_splits(
    df: pd.DataFrame,
    ratios: dict[str, float] = SPLIT_RATIOS,
    min_failures_per_eval_split: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Sort by UDI and create sequential train/val/test blocks with sufficiency check."""
    sorted_df = df.sort_values("UDI", ascending=True).reset_index(drop=True)
    n_total = len(sorted_df)
    n_train = int(round(n_total * ratios["train"]))
    n_val = int(round(n_total * ratios["val"]))
    n_test = n_total - n_train - n_val

    train_df = sorted_df.iloc[:n_train].copy()
    val_df = sorted_df.iloc[n_train : n_train + n_val].copy()
    test_df = sorted_df.iloc[n_train + n_val :].copy()

    val_fail = int(val_df[TARGET_COLUMN].sum())
    test_fail = int(test_df[TARGET_COLUMN].sum())
    fallback_triggered = False
    protocol_note = (
        "Sequential UDI blocks (60% train / 20% val / 20% test) satisfy "
        f"minimum failure sufficiency (>= {min_failures_per_eval_split} failures in val and test)."
    )

    if val_fail < min_failures_per_eval_split or test_fail < min_failures_per_eval_split:
        fallback_triggered = True
        # Deterministic fallback: stratified block-preserving split if sequential block lacks failures
        from sklearn.model_selection import StratifiedShuffleSplit

        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=42)
        train_idx, temp_idx = next(sss1.split(sorted_df, sorted_df[TARGET_COLUMN]))
        train_df = sorted_df.iloc[train_idx].sort_values("UDI").reset_index(drop=True)
        temp_df = sorted_df.iloc[temp_idx].sort_values("UDI").reset_index(drop=True)
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
        val_idx, test_idx = next(sss2.split(temp_df, temp_df[TARGET_COLUMN]))
        val_df = temp_df.iloc[val_idx].sort_values("UDI").reset_index(drop=True)
        test_df = temp_df.iloc[test_idx].sort_values("UDI").reset_index(drop=True)
        protocol_note = (
            "Fallback stratified split triggered due to insufficient failures in sequential blocks."
        )

    for split_name, sdf in [("train", train_df), ("val", val_df), ("test", test_df)]:
        sdf["split"] = split_name

    # Audit cross-split feature duplicates
    feature_cols = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    train_feat_tuples = set(
        train_df[feature_cols].itertuples(index=False, name=None)
    )
    val_feat_tuples = set(val_df[feature_cols].itertuples(index=False, name=None))
    test_feat_tuples = set(test_df[feature_cols].itertuples(index=False, name=None))

    cross_split_audit = {
        "train_val_feature_overlap": len(train_feat_tuples & val_feat_tuples),
        "train_test_feature_overlap": len(train_feat_tuples & test_feat_tuples),
        "val_test_feature_overlap": len(val_feat_tuples & test_feat_tuples),
    }

    manifest = {
        "protocol_name": "sequential_udi_blocks" if not fallback_triggered else "stratified_fallback",
        "fallback_triggered": fallback_triggered,
        "protocol_note": protocol_note,
        "order_proxy": "UDI ascending (no physical timestamp interval claimed)",
        "ratios_requested": ratios,
        "row_counts_before_split": n_total,
        "splits": {
            "train": {
                "rows": int(len(train_df)),
                "normal": int((train_df[TARGET_COLUMN] == 0).sum()),
                "failure": int((train_df[TARGET_COLUMN] == 1).sum()),
                "failure_rate": float(train_df[TARGET_COLUMN].mean()),
                "udi_min": int(train_df["UDI"].min()),
                "udi_max": int(train_df["UDI"].max()),
                "type_counts": {
                    k: int(v) for k, v in train_df["Type"].value_counts().to_dict().items()
                },
            },
            "val": {
                "rows": int(len(val_df)),
                "normal": int((val_df[TARGET_COLUMN] == 0).sum()),
                "failure": int((val_df[TARGET_COLUMN] == 1).sum()),
                "failure_rate": float(val_df[TARGET_COLUMN].mean()),
                "udi_min": int(val_df["UDI"].min()),
                "udi_max": int(val_df["UDI"].max()),
                "type_counts": {
                    k: int(v) for k, v in val_df["Type"].value_counts().to_dict().items()
                },
            },
            "test": {
                "rows": int(len(test_df)),
                "normal": int((test_df[TARGET_COLUMN] == 0).sum()),
                "failure": int((test_df[TARGET_COLUMN] == 1).sum()),
                "failure_rate": float(test_df[TARGET_COLUMN].mean()),
                "udi_min": int(test_df["UDI"].min()),
                "udi_max": int(test_df["UDI"].max()),
                "type_counts": {
                    k: int(v) for k, v in test_df["Type"].value_counts().to_dict().items()
                },
            },
        },
        "cross_split_audit": cross_split_audit,
        "oversampling_applied": False,
    }
    return train_df, val_df, test_df, manifest


def compute_distribution_shift(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> pd.DataFrame:
    """Measure numeric distribution shift across sequential blocks on normal rows."""
    train_norm = train_df[train_df[TARGET_COLUMN] == 0]
    val_norm = val_df[val_df[TARGET_COLUMN] == 0]
    test_norm = test_df[test_df[TARGET_COLUMN] == 0]

    rows: list[dict[str, Any]] = []
    for col in NUMERIC_FEATURES:
        tr_vals = train_norm[col].to_numpy(dtype=float)
        va_vals = val_norm[col].to_numpy(dtype=float)
        te_vals = test_norm[col].to_numpy(dtype=float)
        ks_val = stats.ks_2samp(tr_vals, va_vals)
        ks_test = stats.ks_2samp(tr_vals, te_vals)
        tr_std = float(np.std(tr_vals)) if np.std(tr_vals) > 0 else 1.0
        rows.append(
            {
                "feature": col,
                "train_normal_mean": float(np.mean(tr_vals)),
                "train_normal_std": float(np.std(tr_vals)),
                "val_normal_mean": float(np.mean(va_vals)),
                "test_normal_mean": float(np.mean(te_vals)),
                "val_smd": float((np.mean(va_vals) - np.mean(tr_vals)) / tr_std),
                "test_smd": float((np.mean(te_vals) - np.mean(tr_vals)) / tr_std),
                "ks_stat_train_vs_val": float(ks_val.statistic),
                "ks_pval_train_vs_val": float(ks_val.pvalue),
                "ks_stat_train_vs_test": float(ks_test.statistic),
                "ks_pval_train_vs_test": float(ks_test.pvalue),
            }
        )
    return pd.DataFrame(rows)


def run_data_preparation(
    raw_csv_path: Path = RAW_DATASET_PATH,
    output_dir: Path = PROCESSED_DIR,
    expected_sha256: str | None = EXPECTED_DATASET_SHA256,
) -> dict[str, Any]:
    """Execute full data audit, EDA summary, and sequential split export."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df, actual_sha256 = load_and_validate_raw_csv(
        raw_csv_path, expected_sha256=expected_sha256
    )

    n_raw = int(len(df))
    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    udi_sorted_monotonic = bool(df["UDI"].is_monotonic_increasing)
    udi_gaps = int((df["UDI"].sort_values().diff().dropna() != 1).sum())

    inconsistent_df, mode_audit = audit_failure_modes(df)
    duplicate_audit = audit_duplicates(df)

    # Numeric descriptive stats across full raw dataset
    sensor_stats: dict[str, dict[str, float]] = {}
    for col in NUMERIC_FEATURES:
        s = df[col]
        sensor_stats[col] = {
            "min": float(s.min()),
            "p05": float(s.quantile(0.05)),
            "median": float(s.median()),
            "mean": float(s.mean()),
            "p95": float(s.quantile(0.95)),
            "max": float(s.max()),
            "std": float(s.std()),
            "iqr": float(s.quantile(0.75) - s.quantile(0.25)),
        }

    type_distribution = {
        k: {
            "count": int((df["Type"] == k).sum()),
            "share": float((df["Type"] == k).mean()),
            "failures": int(((df["Type"] == k) & (df[TARGET_COLUMN] == 1)).sum()),
            "failure_rate": float(
                df.loc[df["Type"] == k, TARGET_COLUMN].mean()
            ),
        }
        for k in PRODUCT_TYPES
    }

    train_df, val_df, test_df, split_manifest = make_sequential_splits(df)
    shift_df = compute_distribution_shift(train_df, val_df, test_df)

    # Save processed splits
    train_df.to_csv(output_dir / "train.csv", index=False, encoding="utf-8")
    val_df.to_csv(output_dir / "val.csv", index=False, encoding="utf-8")
    test_df.to_csv(output_dir / "test.csv", index=False, encoding="utf-8")
    inconsistent_df.to_csv(
        output_dir / "audit_inconsistencies.csv", index=False, encoding="utf-8"
    )
    shift_df.to_csv(output_dir / "distribution_shift.csv", index=False, encoding="utf-8")

    label_mapping = {
        "target_column": TARGET_COLUMN,
        "classes": {"0": "Normal", "1": "Machine failure"},
        "observation_unit": "Single synthetic industrial machine measurement row indexed by UDI",
        "primary_metrics": [
            "Average Precision (PR-AUC)",
            "ROC-AUC",
            "Recall at calibrated FPR <= 5%",
            "FPR actual",
            "Precision",
            "F1-Score",
        ],
        "usage_limits": (
            "Trained on synthetic UCI AI4I 2020 observations; detects anomalous sensor state "
            "at measurement time without claiming root cause, time-to-failure, or real-plant transfer."
        ),
        "failure_mode_columns_audit_only": FAILURE_MODE_LABELS,
        "excluded_from_features": ["UDI", "Product ID", *FAILURE_MODE_COLUMNS],
        "model_input_features": [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES],
        "product_types": PRODUCT_TYPES,
    }

    eda_summary = {
        "dataset_path": str(raw_csv_path),
        "sha256_verified": actual_sha256,
        "row_count_raw": n_raw,
        "row_count_after_cleaning": n_raw,
        "missing_values_per_column": missing_counts,
        "total_missing_values": int(sum(missing_counts.values())),
        "udi_initially_monotonic": udi_sorted_monotonic,
        "udi_non_unit_gaps": udi_gaps,
        "sensor_stats": sensor_stats,
        "type_distribution": type_distribution,
        "failure_mode_audit": mode_audit,
        "duplicate_audit": duplicate_audit,
        "leakage_checks": {
            "forbidden_features_excluded": ["UDI", "Product ID", *FAILURE_MODE_COLUMNS],
            "preprocessing_fit_scope": "Normal observations in train split only (Machine failure == 0)",
            "oversampling_val_test": False,
        },
    }

    with (output_dir / "eda_summary.json").open("w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)
    with (output_dir / "split_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(split_manifest, f, indent=2)
    with (output_dir / "label_mapping.json").open("w", encoding="utf-8") as f:
        json.dump(label_mapping, f, indent=2)
    with (output_dir / "duplicate_audit.json").open("w", encoding="utf-8") as f:
        json.dump(duplicate_audit, f, indent=2)

    return {
        "eda_summary": eda_summary,
        "split_manifest": split_manifest,
        "distribution_shift": shift_df.to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and audit AI4I 2020 dataset.")
    parser.add_argument("--input", type=Path, default=RAW_DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()
    result = run_data_preparation(raw_csv_path=args.input, output_dir=args.output_dir)
    print(json.dumps(result["split_manifest"]["splits"], indent=2))
    print("Data preparation completed successfully.")


if __name__ == "__main__":
    main()
