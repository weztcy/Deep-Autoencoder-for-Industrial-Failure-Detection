"""Isolated smoke run and end-to-end verification tests."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import METRICS_DIR, MODELS_DIR, NUMERIC_FEATURES, PROCESSED_DIR
from src.data_prep import load_and_validate_raw_csv, run_data_preparation
from src.inference import (
    load_inference_bundle,
    predict_single_observation,
    validate_observation_input,
)
from src.train_eval import run_training_and_evaluation


def _create_mini_dataset(csv_path: Path, n_rows: int = 150, seed: int = 123) -> None:
    """Create a small synthetic AI4I-schema dataset intentionally separated from full runs."""
    rng = np.random.default_rng(seed)
    types = rng.choice(["L", "M", "H"], size=n_rows, p=[0.6, 0.3, 0.1])
    air_temp = rng.normal(300.0, 1.5, size=n_rows)
    proc_temp = air_temp + 10.0 + rng.normal(0.0, 0.5, size=n_rows)
    rpm = rng.normal(1520.0, 110.0, size=n_rows)
    torque = rng.normal(40.0, 8.0, size=n_rows)
    wear = rng.uniform(0.0, 220.0, size=n_rows)

    # Inject clear failures evenly across blocks so val & test both have sufficient failures
    mf = np.zeros(n_rows, dtype=int)
    twf = np.zeros(n_rows, dtype=int)
    hdf = np.zeros(n_rows, dtype=int)
    fail_indices = list(range(5, n_rows, 5))  # 30 failures distributed across all splits
    for idx in fail_indices:
        mf[idx] = 1
        if idx % 2 == 0:
            twf[idx] = 1
            wear[idx] = 245.0
            torque[idx] += 28.0
        else:
            hdf[idx] = 1
            air_temp[idx] += 8.0
            rpm[idx] -= 320.0

    df = pd.DataFrame(
        {
            "UDI": np.arange(1, n_rows + 1),
            "Product ID": [f"{t}{10000 + i}" for i, t in enumerate(types)],
            "Type": types,
            "Air temperature [K]": np.round(air_temp, 1),
            "Process temperature [K]": np.round(proc_temp, 1),
            "Rotational speed [rpm]": np.round(rpm).astype(int),
            "Torque [Nm]": np.round(torque, 1),
            "Tool wear [min]": np.round(wear).astype(int),
            "Machine failure": mf,
            "TWF": twf,
            "HDF": hdf,
            "PWF": np.zeros(n_rows, dtype=int),
            "OSF": np.zeros(n_rows, dtype=int),
            "RNF": np.zeros(n_rows, dtype=int),
        }
    )
    df.to_csv(csv_path, index=False, encoding="utf-8")


def _assert_raises(fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except Exception:
        return
    raise AssertionError(f"Expected {fn.__name__} to raise an exception, but it succeeded.")


def run_isolated_smoke_test() -> dict[str, str]:
    """Run small-input smoke test in an isolated temp workspace."""
    with tempfile.TemporaryDirectory(prefix="ai4i_smoke_") as tmp:
        root = Path(tmp)
        mini_csv = root / "mini_ai4i.csv"
        proc_dir = root / "processed"
        mod_dir = root / "models"
        met_dir = root / "metrics"

        _create_mini_dataset(mini_csv, n_rows=150)
        prep_res = run_data_preparation(
            raw_csv_path=mini_csv, output_dir=proc_dir, expected_sha256=None
        )
        assert prep_res["eda_summary"]["row_count_raw"] == 150

        train_res = run_training_and_evaluation(
            processed_dir=proc_dir,
            models_dir=mod_dir,
            metrics_dir=met_dir,
            seed=42,
            max_epochs=4,
            prefer_cpu=True,
        )
        assert len(train_res["test_comparison_main"]) == 3

        # Verify inference bundle parity with batch test_predictions.csv
        bundle = load_inference_bundle(models_dir=mod_dir)
        test_preds = pd.read_csv(met_dir / "test_predictions.csv", encoding="utf-8")
        sample_row = test_preds.iloc[0]
        payload = {"Type": sample_row["Type"]}
        for col in NUMERIC_FEATURES:
            payload[col] = float(sample_row[col])
        pred = predict_single_observation(bundle, payload)
        batch_score = float(sample_row["score_deep_autoencoder"])
        assert np.isclose(pred["anomaly_score"], batch_score, atol=1e-5), (
            f"Parity mismatch: {pred['anomaly_score']} vs {batch_score}"
        )

        # Negative / error-handling checks
        _assert_raises(load_and_validate_raw_csv, root / "missing.csv", None)
        bad_csv = root / "bad_cols.csv"
        bad_csv.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
        _assert_raises(load_and_validate_raw_csv, bad_csv, None)

        bad_utf8 = root / "bad_utf8.csv"
        bad_utf8.write_bytes(b"\xff\xfe\x00\x00invalid")
        _assert_raises(load_and_validate_raw_csv, bad_utf8, None)

        _assert_raises(validate_observation_input, {**payload, "Type": ""})
        _assert_raises(validate_observation_input, {**payload, "Type": "X"})
        _assert_raises(validate_observation_input, {**payload, "Torque [Nm]": "nan"})
        _assert_raises(validate_observation_input, {**payload, "Torque [Nm]": 9999.0})
        _assert_raises(
            validate_observation_input,
            {**payload, "Torque [Nm]": "1" * 40},
        )

    return {
        "isolated_smoke_test": "PASSED",
        "parity_check": "PASSED",
        "error_handling_checks": "PASSED",
    }


def verify_production_artifacts() -> dict[str, object]:
    """Verify production split repeatability and Demo-vs-batch inference parity."""
    bundle = load_inference_bundle(models_dir=MODELS_DIR)
    test_preds = pd.read_csv(METRICS_DIR / "test_predictions.csv", encoding="utf-8")
    test_raw = pd.read_csv(PROCESSED_DIR / "test.csv", encoding="utf-8")
    assert len(test_preds) == len(test_raw)

    max_diff = 0.0
    checked = 0
    for idx in [0, 10, 100, 500, len(test_preds) - 1]:
        row = test_preds.iloc[idx]
        payload = {"Type": row["Type"]}
        for col in NUMERIC_FEATURES:
            payload[col] = float(row[col])
        res = predict_single_observation(bundle, payload, enforce_bounds=True)
        diff = abs(res["anomaly_score"] - float(row["score_deep_autoencoder"]))
        max_diff = max(max_diff, diff)
        assert diff < 1e-5, f"Production parity mismatch at row {idx}: {diff}"
        assert res["alarm"] == bool(row["pred_deep_autoencoder"]), (
            f"Alarm parity mismatch at row {idx}"
        )
        checked += 1

    # Verify repeatability of sequential split manifest in temp dir
    with tempfile.TemporaryDirectory(prefix="ai4i_repeat_") as tmp:
        rep = run_data_preparation(output_dir=Path(tmp))
        with (PROCESSED_DIR / "split_manifest.json").open("r", encoding="utf-8") as f:
            prod_manifest = json.load(f)
        assert rep["split_manifest"]["splits"] == prod_manifest["splits"], (
            "Split repeatability check failed!"
        )

    return {
        "production_parity_checked_rows": checked,
        "max_score_diff": max_diff,
        "split_repeatability": "PASSED",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated smoke tests and optional prod verification.")
    parser.add_argument(
        "--verify-production",
        action="store_true",
        help="Also verify parity and repeatability against saved production artifacts.",
    )
    args = parser.parse_args()
    res = run_isolated_smoke_test()
    if args.verify_production:
        res.update(verify_production_artifacts())
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
