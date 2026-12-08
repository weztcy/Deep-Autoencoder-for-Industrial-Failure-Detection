"""Training, validation calibration, ablation, and frozen test evaluation."""

from __future__ import annotations

import argparse
import json
import platform
import random
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    AE_DEFAULT_CONFIG,
    FAILURE_MODE_COLUMNS,
    METRICS_DIR,
    MODELS_DIR,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    PRODUCT_TYPES,
    RANDOM_SEED,
    TARGET_COLUMN,
    TARGET_FPR_LIMIT,
)
from src.features import IndustrialPreprocessor
from src.models import ConditionalDeepAutoencoder


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def calibrate_threshold_max_recall_under_fpr(
    y_true: np.ndarray,
    scores: np.ndarray,
    max_fpr: float = TARGET_FPR_LIMIT,
) -> dict[str, float]:
    """Select threshold maximizing recall on validation subject to FPR <= max_fpr."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    n_neg = int((y_true == 0).sum())
    n_pos = int((y_true == 1).sum())
    if n_neg == 0 or n_pos == 0:
        raise ValueError("Validation set must contain both normal and failure rows.")

    # Evaluate exact candidate thresholds from unique normal+positive scores
    unique_scores = np.unique(scores)
    # Candidate thresholds just above or at unique scores
    candidates = np.concatenate([unique_scores, [unique_scores[-1] + 1e-9]])

    best_thr = float(candidates[-1])
    best_recall = -1.0
    best_precision = -1.0
    best_fpr = 1.0

    for thr in candidates:
        preds = (scores >= thr).astype(int)
        fp = int(((preds == 1) & (y_true == 0)).sum())
        tp = int(((preds == 1) & (y_true == 1)).sum())
        fpr = fp / n_neg
        if fpr <= max_fpr + 1e-12:
            recall = tp / n_pos
            precision = tp / max(tp + fp, 1)
            if (recall > best_recall) or (
                np.isclose(recall, best_recall) and precision > best_precision
            ):
                best_recall = recall
                best_precision = precision
                best_fpr = fpr
                best_thr = float(thr)

    # Fallback: quantile of normal validation scores if strict constraint could not be met
    if best_recall < 0:
        normal_scores = scores[y_true == 0]
        best_thr = float(np.quantile(normal_scores, 1.0 - max_fpr))
        preds = (scores >= best_thr).astype(int)
        fp = int(((preds == 1) & (y_true == 0)).sum())
        tp = int(((preds == 1) & (y_true == 1)).sum())
        best_fpr = fp / n_neg
        best_recall = tp / n_pos
        best_precision = tp / max(tp + fp, 1)

    return {
        "threshold": float(best_thr),
        "val_recall_at_threshold": float(best_recall),
        "val_precision_at_threshold": float(best_precision),
        "val_fpr_at_threshold": float(best_fpr),
        "target_fpr_limit": float(max_fpr),
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute ranking and thresholded metrics for binary failure detection."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    preds = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    support_total = int(len(y_true))
    support_pos = int(tp + fn)
    support_neg = int(tn + fp)

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        float(2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
    fpr = float(fp / support_neg) if support_neg > 0 else 0.0
    specificity = float(tn / support_neg) if support_neg > 0 else 0.0

    ap = (
        float(average_precision_score(y_true, scores))
        if 0 < support_pos < support_total
        else float("nan")
    )
    roc_auc = (
        float(roc_auc_score(y_true, scores))
        if 0 < support_pos < support_total
        else float("nan")
    )

    return {
        "ap": ap,
        "roc_auc": roc_auc,
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "specificity": specificity,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "support_total": support_total,
        "support_failure": support_pos,
        "support_normal": support_neg,
    }


def train_single_autoencoder(
    x_num_train: np.ndarray,
    x_cond_train: np.ndarray | None,
    x_num_val_norm: np.ndarray,
    x_cond_val_norm: np.ndarray | None,
    bottleneck_dim: int,
    hidden_dims: list[int],
    dropout: float,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    min_delta: float,
    device: torch.device,
    seed: int,
) -> tuple[ConditionalDeepAutoencoder, pd.DataFrame, dict[str, Any]]:
    """Train ConditionalDeepAutoencoder strictly on normal train rows with val-normal early stopping."""
    set_global_seed(seed)
    cond_dim = 0 if x_cond_train is None else int(x_cond_train.shape[1])
    model = ConditionalDeepAutoencoder(
        num_dim=int(x_num_train.shape[1]),
        cond_dim=cond_dim,
        hidden_dims=hidden_dims,
        bottleneck_dim=bottleneck_dim,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    criterion = nn.MSELoss(reduction="mean")

    if x_cond_train is not None:
        train_ds = TensorDataset(
            torch.from_numpy(x_num_train), torch.from_numpy(x_cond_train)
        )
    else:
        train_ds = TensorDataset(torch.from_numpy(x_num_train))

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=generator
    )

    val_num_t = torch.from_numpy(x_num_val_norm).to(device)
    val_cond_t = (
        torch.from_numpy(x_cond_val_norm).to(device)
        if x_cond_val_norm is not None
        else None
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history_rows: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        n_samples = 0
        for batch in train_loader:
            b_num = batch[0].to(device)
            b_cond = batch[1].to(device) if len(batch) > 1 else None
            optimizer.zero_grad()
            recon, _ = model(b_num, b_cond)
            loss = criterion(recon, b_num)
            loss.backward()
            optimizer.step()
            bs = int(b_num.size(0))
            running_loss += float(loss.item()) * bs
            n_samples += bs

        train_loss = running_loss / max(n_samples, 1)

        model.eval()
        with torch.no_grad():
            val_recon, _ = model(val_num_t, val_cond_t)
            val_loss = float(criterion(val_recon, val_num_t).item())

        scheduler.step(val_loss)
        current_lr = float(optimizer.param_groups[0]["lr"])
        history_rows.append(
            {
                "epoch": epoch,
                "train_normal_mse": train_loss,
                "val_normal_mse": val_loss,
                "lr": current_lr,
            }
        )

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    elapsed = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    param_count = int(sum(p.numel() for p in model.parameters()))
    info = {
        "best_epoch": best_epoch,
        "epochs_ran": len(history_rows),
        "best_val_normal_mse": float(best_val_loss),
        "train_duration_sec": float(elapsed),
        "param_count": param_count,
    }
    return model, pd.DataFrame(history_rows), info


def fit_type_conditioned_robust_z(
    normal_train_df: pd.DataFrame,
    numeric_features: list[str],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Fit per-Type median and MAD on normal train rows for fair feature-budget baseline."""
    stats_by_type: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    x_all = normal_train_df[numeric_features].to_numpy(dtype=np.float64)
    global_med = np.median(x_all, axis=0)
    global_mad = np.maximum(1.4826 * np.median(np.abs(x_all - global_med), axis=0), 1e-6)

    for t in PRODUCT_TYPES:
        sub = normal_train_df[normal_train_df["Type"] == t]
        if len(sub) < 10:
            stats_by_type[t] = (global_med, global_mad)
            continue
        x_t = sub[numeric_features].to_numpy(dtype=np.float64)
        med = np.median(x_t, axis=0)
        mad = 1.4826 * np.median(np.abs(x_t - med), axis=0)
        zero_mask = mad <= 1e-8
        if np.any(zero_mask):
            iqr = np.percentile(x_t, 75, axis=0) - np.percentile(x_t, 25, axis=0)
            mad = np.where(zero_mask, np.where(iqr > 1e-8, iqr / 1.349, global_mad), mad)
        stats_by_type[t] = (med, mad)
    return stats_by_type


def score_type_conditioned_robust_z(
    df: pd.DataFrame,
    numeric_features: list[str],
    stats_by_type: dict[str, tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Compute mean squared robust z-score conditioned on product Type."""
    x_num = df[numeric_features].to_numpy(dtype=np.float64)
    types = df["Type"].astype(str).to_numpy()
    scores = np.zeros(len(df), dtype=np.float64)
    for t in PRODUCT_TYPES:
        mask = types == t
        if np.any(mask):
            med, mad = stats_by_type[t]
            z = (x_num[mask] - med) / mad
            scores[mask] = np.mean(z ** 2, axis=1)
    return scores


def run_training_and_evaluation(
    processed_dir: Path = PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    metrics_dir: Path = METRICS_DIR,
    seed: int = RANDOM_SEED,
    max_epochs: int = int(AE_DEFAULT_CONFIG["max_epochs"]),
    prefer_cpu: bool = True,
) -> dict[str, Any]:
    """Train baselines & Deep Autoencoder, calibrate on val, and evaluate frozen test."""
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(seed)

    train_df = pd.read_csv(processed_dir / "train.csv", encoding="utf-8")
    val_df = pd.read_csv(processed_dir / "val.csv", encoding="utf-8")
    test_df = pd.read_csv(processed_dir / "test.csv", encoding="utf-8")

    # Strictly use normal observations from train for fitting
    train_norm = train_df[train_df[TARGET_COLUMN] == 0].reset_index(drop=True)
    val_norm = val_df[val_df[TARGET_COLUMN] == 0].reset_index(drop=True)

    y_val = val_df[TARGET_COLUMN].to_numpy(dtype=int)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=int)

    preprocessor = IndustrialPreprocessor().fit(train_norm)
    preprocessor.save(models_dir)

    x_num_tr_norm, x_type_tr_norm, x_all_tr_norm = preprocessor.transform(train_norm)
    x_num_va_norm, x_type_va_norm, _ = preprocessor.transform(val_norm)
    x_num_va, x_type_va, x_all_va = preprocessor.transform(val_df)
    x_num_te, x_type_te, x_all_te = preprocessor.transform(test_df)

    # Compute device (use lightweight CPU profile by default unless GPU explicitly requested)
    if not prefer_cpu and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # 1. Baseline A: Robust Z-Score (Type-conditioned for same feature budget + numeric-only ablation)
    rz_type_stats = fit_type_conditioned_robust_z(train_norm, NUMERIC_FEATURES)
    rz_val_scores = score_type_conditioned_robust_z(val_df, NUMERIC_FEATURES, rz_type_stats)
    rz_test_scores = score_type_conditioned_robust_z(test_df, NUMERIC_FEATURES, rz_type_stats)

    rz_num_val_scores = np.mean(preprocessor.compute_robust_z_matrix(val_df) ** 2, axis=1)
    rz_num_test_scores = np.mean(preprocessor.compute_robust_z_matrix(test_df) ** 2, axis=1)

    # 2. Baseline B: Isolation Forest (same feature budget: numeric + Type; plus numeric-only ablation)
    t_if0 = time.perf_counter()
    if_model = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=seed,
        n_jobs=1,
    )
    if_model.fit(x_all_tr_norm)
    if_duration = time.perf_counter() - t_if0
    if_val_scores = -if_model.decision_function(x_all_va)
    if_test_scores = -if_model.decision_function(x_all_te)
    joblib.dump(if_model, models_dir / "isolation_forest.joblib")

    if_num_model = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=seed,
        n_jobs=1,
    )
    if_num_model.fit(x_num_tr_norm)
    if_num_val_scores = -if_num_model.decision_function(x_num_va)
    if_num_test_scores = -if_num_model.decision_function(x_num_te)

    # 3. Primary Model: Deep Autoencoder with bottleneck validation check (z in [2, 3, 4])
    hidden_dims = list(AE_DEFAULT_CONFIG["hidden_dims"])  # type: ignore[arg-type]
    dropout = float(AE_DEFAULT_CONFIG["dropout"])
    batch_size = int(AE_DEFAULT_CONFIG["batch_size"])
    lr = float(AE_DEFAULT_CONFIG["learning_rate"])
    weight_decay = float(AE_DEFAULT_CONFIG["weight_decay"])
    patience = int(AE_DEFAULT_CONFIG["early_stopping_patience"])
    min_delta = float(AE_DEFAULT_CONFIG["min_delta"])

    val_num_t = torch.from_numpy(x_num_va).to(device)
    val_type_t = torch.from_numpy(x_type_va).to(device)
    test_num_t = torch.from_numpy(x_num_te).to(device)
    test_type_t = torch.from_numpy(x_type_te).to(device)

    bottleneck_candidates = [2, 3, 4]
    bottleneck_trials: list[dict[str, Any]] = []
    best_ae_bundle: dict[str, Any] | None = None

    for z_dim in bottleneck_candidates:
        ae_cand, hist_cand, info_cand = train_single_autoencoder(
            x_num_train=x_num_tr_norm,
            x_cond_train=x_type_tr_norm,
            x_num_val_norm=x_num_va_norm,
            x_cond_val_norm=x_type_va_norm,
            bottleneck_dim=z_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
            batch_size=batch_size,
            learning_rate=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            patience=patience,
            min_delta=min_delta,
            device=device,
            seed=seed,
        )
        cand_val_scores, _, _ = ae_cand.reconstruction_errors(val_num_t, val_type_t)
        cand_val_ap = float(average_precision_score(y_val, cand_val_scores))
        cand_val_auc = float(roc_auc_score(y_val, cand_val_scores))
        cand_cal = calibrate_threshold_max_recall_under_fpr(y_val, cand_val_scores)
        cand_val_metrics = compute_classification_metrics(
            y_val, cand_val_scores, cand_cal["threshold"]
        )

        trial_row = {
            "model": f"Deep Autoencoder (z={z_dim}, Type-cond)",
            "bottleneck_dim": z_dim,
            "best_epoch": info_cand["best_epoch"],
            "val_normal_mse": info_cand["best_val_normal_mse"],
            "val_ap": cand_val_ap,
            "val_roc_auc": cand_val_auc,
            "val_recall_at_5pct_fpr": cand_val_metrics["recall"],
            "val_fpr": cand_val_metrics["fpr"],
            "param_count": info_cand["param_count"],
            "train_duration_sec": info_cand["train_duration_sec"],
        }
        bottleneck_trials.append(trial_row)

        # Selection rule strictly on validation AP (tie-break by validation recall)
        if best_ae_bundle is None or (
            cand_val_ap > best_ae_bundle["val_ap"]
            or (
                np.isclose(cand_val_ap, best_ae_bundle["val_ap"])
                and cand_val_metrics["recall"] > best_ae_bundle["val_recall"]
            )
        ):
            best_ae_bundle = {
                "model": ae_cand,
                "history": hist_cand,
                "info": info_cand,
                "bottleneck_dim": z_dim,
                "val_scores": cand_val_scores,
                "val_ap": cand_val_ap,
                "val_recall": cand_val_metrics["recall"],
            }

    assert best_ae_bundle is not None
    best_ae: ConditionalDeepAutoencoder = best_ae_bundle["model"]
    ae_history: pd.DataFrame = best_ae_bundle["history"]
    ae_info: dict[str, Any] = best_ae_bundle["info"]
    selected_z_dim = int(best_ae_bundle["bottleneck_dim"])

    ae_val_scores, ae_val_sq_err, ae_val_recon = best_ae.reconstruction_errors(
        val_num_t, val_type_t
    )
    ae_test_scores, ae_test_sq_err, ae_test_recon = best_ae.reconstruction_errors(
        test_num_t, test_type_t
    )

    # Numeric-only Deep Autoencoder ablation using the selected bottleneck_dim
    ae_num_only, _, ae_num_info = train_single_autoencoder(
        x_num_train=x_num_tr_norm,
        x_cond_train=None,
        x_num_val_norm=x_num_va_norm,
        x_cond_val_norm=None,
        bottleneck_dim=selected_z_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
        batch_size=batch_size,
        learning_rate=lr,
        weight_decay=weight_decay,
        max_epochs=max_epochs,
        patience=patience,
        min_delta=min_delta,
        device=device,
        seed=seed,
    )
    ae_num_val_scores, _, _ = ae_num_only.reconstruction_errors(val_num_t, None)
    ae_num_test_scores, _, _ = ae_num_only.reconstruction_errors(test_num_t, None)

    # Save Deep Autoencoder checkpoint
    checkpoint_path = models_dir / "best_autoencoder.pt"
    torch.save(
        {
            "model_state_dict": best_ae.state_dict(),
            "architecture": {
                "num_dim": 5,
                "cond_dim": 3,
                "hidden_dims": hidden_dims,
                "bottleneck_dim": selected_z_dim,
                "dropout": dropout,
            },
            "training_info": ae_info,
            "seed": seed,
            "categorical_decision": (
                "Type one-hot [L, M, H] used as un-reconstructed conditioning input to encoder "
                "and decoder; reconstruction MSE computed over the 5 scaled physical sensors."
            ),
            "scored_sensors": NUMERIC_FEATURES,
        },
        checkpoint_path,
    )
    ae_history.to_csv(metrics_dir / "training_history.csv", index=False, encoding="utf-8")

    # Calibrate thresholds on validation ONLY, then evaluate on frozen test
    model_specs = [
        ("Deep Autoencoder", ae_val_scores, ae_test_scores, "numeric + Type (cond)"),
        ("Isolation Forest", if_val_scores, if_test_scores, "numeric + Type"),
        ("Robust Z-Score", rz_val_scores, rz_test_scores, "numeric + Type (cond)"),
    ]
    ablation_specs = [
        ("Deep Autoencoder (Numeric-Only)", ae_num_val_scores, ae_num_test_scores, "numeric only"),
        ("Isolation Forest (Numeric-Only)", if_num_val_scores, if_num_test_scores, "numeric only"),
        ("Robust Z-Score (Numeric-Only)", rz_num_val_scores, rz_num_test_scores, "numeric only"),
    ]

    comparison_rows: list[dict[str, Any]] = []
    thresholds_by_model: dict[str, dict[str, float]] = {}
    pr_roc_curves: dict[str, dict[str, list[float]]] = {}

    for name, v_scores, t_scores, feat_budget in [*model_specs, *ablation_specs]:
        cal = calibrate_threshold_max_recall_under_fpr(y_val, v_scores, TARGET_FPR_LIMIT)
        thr = cal["threshold"]
        thresholds_by_model[name] = cal
        val_m = compute_classification_metrics(y_val, v_scores, thr)
        test_m = compute_classification_metrics(y_test, t_scores, thr)

        for split_label, m in [("validation", val_m), ("test", test_m)]:
            comparison_rows.append(
                {
                    "model": name,
                    "feature_budget": feat_budget,
                    "split": split_label,
                    **m,
                }
            )

        if name in {"Deep Autoencoder", "Isolation Forest", "Robust Z-Score"}:
            prec_arr, rec_arr, _ = precision_recall_curve(y_test, t_scores)
            fpr_arr, tpr_arr, _ = roc_curve(y_test, t_scores)
            pr_roc_curves[name] = {
                "pr_precision": [float(x) for x in prec_arr],
                "pr_recall": [float(x) for x in rec_arr],
                "roc_fpr": [float(x) for x in fpr_arr],
                "roc_tpr": [float(x) for x in tpr_arr],
            }

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(metrics_dir / "model_comparison.csv", index=False, encoding="utf-8")

    # Separate primary vs ablation table for clean reporting
    ablation_df = pd.DataFrame(bottleneck_trials)
    ablation_df.to_csv(metrics_dir / "bottleneck_ablation.csv", index=False, encoding="utf-8")

    # Save frozen threshold config for inference & Streamlit
    ae_cal = thresholds_by_model["Deep Autoencoder"]
    threshold_config = {
        "primary_model": "Deep Autoencoder",
        "selected_bottleneck_dim": selected_z_dim,
        "calibration_rule": f"Maximize validation recall subject to validation FPR <= {TARGET_FPR_LIMIT:.2%}",
        "threshold": ae_cal["threshold"],
        "val_fpr_at_threshold": ae_cal["val_fpr_at_threshold"],
        "val_recall_at_threshold": ae_cal["val_recall_at_threshold"],
        "val_precision_at_threshold": ae_cal["val_precision_at_threshold"],
        "all_model_thresholds": thresholds_by_model,
        "scored_sensors": NUMERIC_FEATURES,
    }
    with (models_dir / "threshold_config.json").open("w", encoding="utf-8") as f:
        json.dump(threshold_config, f, indent=2)

    # Save prediction tables (val & test) with per-sensor squared errors and physical reconstructions
    ae_val_recon_phys = preprocessor.inverse_transform_numeric(ae_val_recon)
    ae_test_recon_phys = preprocessor.inverse_transform_numeric(ae_test_recon)

    def build_pred_df(
        base_df: pd.DataFrame,
        ae_s: np.ndarray,
        ae_sq: np.ndarray,
        ae_rec_phys: np.ndarray,
        if_s: np.ndarray,
        rz_s: np.ndarray,
    ) -> pd.DataFrame:
        out = base_df.copy()
        out["score_deep_autoencoder"] = ae_s
        out["pred_deep_autoencoder"] = (
            ae_s >= thresholds_by_model["Deep Autoencoder"]["threshold"]
        ).astype(int)
        out["score_isolation_forest"] = if_s
        out["pred_isolation_forest"] = (
            if_s >= thresholds_by_model["Isolation Forest"]["threshold"]
        ).astype(int)
        out["score_robust_z"] = rz_s
        out["pred_robust_z"] = (
            rz_s >= thresholds_by_model["Robust Z-Score"]["threshold"]
        ).astype(int)

        err_sum = np.maximum(ae_sq.sum(axis=1), 1e-12)
        for idx, col in enumerate(NUMERIC_FEATURES):
            slug = (
                col.split("[")[0]
                .strip()
                .lower()
                .replace(" ", "_")
            )
            out[f"sq_err_{slug}"] = ae_sq[:, idx]
            out[f"pct_err_{slug}"] = 100.0 * ae_sq[:, idx] / err_sum
            out[f"recon_{slug}"] = ae_rec_phys[:, idx]
        return out

    val_pred_df = build_pred_df(
        val_df, ae_val_scores, ae_val_sq_err, ae_val_recon_phys, if_val_scores, rz_val_scores
    )
    test_pred_df = build_pred_df(
        test_df, ae_test_scores, ae_test_sq_err, ae_test_recon_phys, if_test_scores, rz_test_scores
    )
    val_pred_df.to_csv(metrics_dir / "val_predictions.csv", index=False, encoding="utf-8")
    test_pred_df.to_csv(metrics_dir / "test_predictions.csv", index=False, encoding="utf-8")

    # Breakdown by Product Type on frozen test
    type_rows: list[dict[str, Any]] = []
    for name, _, t_scores, _ in model_specs:
        thr = thresholds_by_model[name]["threshold"]
        for t in PRODUCT_TYPES:
            mask = test_df["Type"].to_numpy() == t
            y_sub = y_test[mask]
            s_sub = t_scores[mask]
            m = compute_classification_metrics(y_sub, s_sub, thr)
            type_rows.append({"model": name, "Type": t, **m})
    breakdown_type_df = pd.DataFrame(type_rows)
    breakdown_type_df.to_csv(metrics_dir / "breakdown_by_type.csv", index=False, encoding="utf-8")

    # Breakdown by Failure Mode on frozen test (detection recall & support)
    mode_rows: list[dict[str, Any]] = []
    for name, _, t_scores, _ in model_specs:
        thr = thresholds_by_model[name]["threshold"]
        preds = (t_scores >= thr).astype(int)
        for mode in FAILURE_MODE_COLUMNS:
            mode_mask = test_df[mode].to_numpy(dtype=int) == 1
            mode_and_mf_mask = mode_mask & (y_test == 1)
            support_mode = int(mode_mask.sum())
            support_mode_mf1 = int(mode_and_mf_mask.sum())
            detected_all = int((preds[mode_mask] == 1).sum()) if support_mode > 0 else 0
            detected_mf1 = (
                int((preds[mode_and_mf_mask] == 1).sum()) if support_mode_mf1 > 0 else 0
            )
            mode_rows.append(
                {
                    "model": name,
                    "failure_mode": mode,
                    "support_mode_rows": support_mode,
                    "support_mode_with_mf1": support_mode_mf1,
                    "detected_mode_rows": detected_all,
                    "recall_on_mode_rows": (
                        float(detected_all / support_mode) if support_mode > 0 else float("nan")
                    ),
                    "detected_mode_mf1": detected_mf1,
                    "recall_on_mode_mf1": (
                        float(detected_mf1 / support_mode_mf1)
                        if support_mode_mf1 > 0
                        else float("nan")
                    ),
                    "mean_score_on_mode": (
                        float(np.mean(t_scores[mode_mask])) if support_mode > 0 else float("nan")
                    ),
                }
            )
    breakdown_mode_df = pd.DataFrame(mode_rows)
    breakdown_mode_df.to_csv(metrics_dir / "breakdown_by_mode.csv", index=False, encoding="utf-8")

    with (metrics_dir / "pr_roc_curves.json").open("w", encoding="utf-8") as f:
        json.dump(pr_roc_curves, f, indent=2)

    # Determine ranking on frozen test AP to document comparison transparently
    test_main_df = comparison_df[
        (comparison_df["split"] == "test")
        & (comparison_df["model"].isin(["Deep Autoencoder", "Isolation Forest", "Robust Z-Score"]))
    ].sort_values("ap", ascending=False)
    best_test_model_by_ap = str(test_main_df.iloc[0]["model"])

    summary_payload = {
        "seed": seed,
        "selected_neural_model": "Deep Autoencoder",
        "selected_bottleneck_dim": selected_z_dim,
        "best_test_model_by_ap": best_test_model_by_ap,
        "demo_checkpoint_path": str(checkpoint_path),
        "threshold_config": threshold_config,
        "training_info": ae_info,
        "isolation_forest_duration_sec": float(if_duration),
        "test_comparison_main": test_main_df.to_dict(orient="records"),
    }
    with (metrics_dir / "metrics_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    run_metadata = {
        "seed": seed,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python_version": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "torch_version": torch.__version__,
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "train_normal_rows": int(len(train_norm)),
        "val_rows": int(len(val_df)),
        "val_normal_rows": int(len(val_norm)),
        "test_rows": int(len(test_df)),
        "ae_hyperparameters": {
            "hidden_dims": hidden_dims,
            "bottleneck_dim": selected_z_dim,
            "dropout": dropout,
            "batch_size": batch_size,
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "max_epochs": max_epochs,
            "early_stopping_patience": patience,
            "min_delta": min_delta,
        },
        "ae_training_info": ae_info,
        "ae_numeric_ablation_info": ae_num_info,
    }
    with (metrics_dir / "run_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(run_metadata, f, indent=2)

    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Deep Autoencoder and baselines, calibrate on val, evaluate on test."
    )
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--metrics-dir", type=Path, default=METRICS_DIR)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--max-epochs", type=int, default=int(AE_DEFAULT_CONFIG["max_epochs"]))
    args = parser.parse_args()

    summary = run_training_and_evaluation(
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
        metrics_dir=args.metrics_dir,
        seed=args.seed,
        max_epochs=args.max_epochs,
    )
    print(json.dumps(summary["test_comparison_main"], indent=2))
    print("Training and evaluation completed successfully.")


if __name__ == "__main__":
    main()
