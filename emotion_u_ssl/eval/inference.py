"""Uncertainty-aware inference rules that genuinely change Top-1 classification.

All 4 rules operate on the exact same trained checkpoint and classifier weights
W in R^{C x E}, plus cohort per-dimension median variance nu in R^{E} estimated
on the training fold:
  1. Standard Cosine:      S_c = s0 * cos(mu_e, w_c)
  2. Scheme A1 (U-Proj):   mu_tilde = (sigma_e^2 + eta * nu)^{-alpha} * mu_e,
                           S_c = s0 * cos(mu_tilde, w_c)
  3. Scheme A2 (U-COS):    M_x = diag((sigma_e^2 + eta * nu)^{-1}),
                           S_c = s0 * (mu^T M_x^alpha w_c) /
                                 (sqrt(mu^T M_x^alpha mu) * sqrt(w_c^T M_x^alpha w_c))
  4. Scheme B (Probit):    m_c = s0 * cos(mu_e, w_hat_c) [or w_c^T mu_e],
                           v_c = sum_j w_hat_{c,j}^2 * (sigma_{e,j}^2 + eta * nu_j),
                           S_c = m_c / sqrt(1 + gamma * v_c)
"""

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .metrics import compute_classification_metrics

EPS = 1.0e-12


def estimate_cohort_variance(train_vars: np.ndarray) -> np.ndarray:
    """Compute per-dimension median variance Sigma_C = diag(nu) on the training fold."""
    return np.median(np.asarray(train_vars, dtype=np.float64), axis=0)


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, EPS)


def score_standard_cosine(
    mu: np.ndarray, weight: np.ndarray, scale: float = 16.0
) -> np.ndarray:
    mu_n = _normalize_rows(np.asarray(mu, dtype=np.float64))
    w_n = _normalize_rows(np.asarray(weight, dtype=np.float64))
    return scale * (mu_n @ w_n.T)


def score_scheme_a1_uproj(
    mu: np.ndarray,
    var: np.ndarray,
    var_c: np.ndarray,
    weight: np.ndarray,
    scale: float = 16.0,
    alpha: float = 0.5,
    eta: float = 1.0,
) -> np.ndarray:
    """Scheme A1: coordinate-wise variance-scaled embedding followed by cosine."""
    mu_f = np.asarray(mu, dtype=np.float64)
    var_f = np.asarray(var, dtype=np.float64)
    var_c_f = np.asarray(var_c, dtype=np.float64)
    denom = np.maximum(var_f + eta * var_c_f[None, :], EPS)
    mu_tilde = np.power(denom, -alpha) * mu_f
    return score_standard_cosine(mu_tilde, weight, scale=scale)


def score_scheme_a2_ucos(
    mu: np.ndarray,
    var: np.ndarray,
    var_c: np.ndarray,
    weight: np.ndarray,
    scale: float = 16.0,
    alpha: float = 0.5,
    eta: float = 1.0,
) -> np.ndarray:
    """Scheme A2: diagonal Mahalanobis cosine under M_x^alpha = (var + eta*var_c)^{-alpha}."""
    mu_f = np.asarray(mu, dtype=np.float64)  # [N, E]
    var_f = np.asarray(var, dtype=np.float64)  # [N, E]
    var_c_f = np.asarray(var_c, dtype=np.float64)  # [E]
    w_n = _normalize_rows(np.asarray(weight, dtype=np.float64))  # [C, E]

    metric = np.power(np.maximum(var_f + eta * var_c_f[None, :], EPS), -alpha)  # [N, E]
    numerator = (mu_f * metric) @ w_n.T  # [N, C]
    mu_norm = np.sqrt(np.maximum(np.sum((mu_f ** 2) * metric, axis=1, keepdims=True), EPS))  # [N, 1]
    w_norm = np.sqrt(np.maximum(metric @ (w_n ** 2).T, EPS))  # [N, C]
    return scale * (numerator / (mu_norm * w_norm))


def score_scheme_b_probit(
    mu: np.ndarray,
    var: np.ndarray,
    var_c: np.ndarray,
    weight: np.ndarray,
    scale: float = 16.0,
    gamma: float = 1.0,
    eta: float = 0.5,
    use_cosine: bool = True,
) -> np.ndarray:
    """Scheme B: class-wise variance propagation + Probit approximation."""
    mu_f = np.asarray(mu, dtype=np.float64)
    var_f = np.asarray(var, dtype=np.float64)
    var_c_f = np.asarray(var_c, dtype=np.float64)
    w_f = np.asarray(weight, dtype=np.float64)

    if use_cosine:
        w_eff = _normalize_rows(w_f)
        mean_logits = scale * (_normalize_rows(mu_f) @ w_eff.T)
    else:
        w_eff = w_f
        mean_logits = mu_f @ w_eff.T

    total_var = np.maximum(var_f + eta * var_c_f[None, :], 0.0)  # [N, E]
    class_var = total_var @ (w_eff ** 2).T  # [N, C]
    denom = np.sqrt(np.maximum(1.0 + gamma * class_var, EPS))
    return mean_logits / denom


def evaluate_all_methods(
    train_mu: np.ndarray,
    train_var: np.ndarray,
    val_mu: np.ndarray,
    val_var: np.ndarray,
    val_labels: np.ndarray,
    test_mu: np.ndarray,
    test_var: np.ndarray,
    test_labels: np.ndarray,
    weight: np.ndarray,
    scale: float = 16.0,
    select_metric: str = "ua",
    alphas: Iterable[float] = (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0),
    etas: Iterable[float] = (0.1, 0.5, 1.0, 2.0),
    gammas: Iterable[float] = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0),
    probit_etas: Iterable[float] = (0.0, 0.1, 0.5, 1.0),
    num_classes: int = 4,
) -> Dict:
    """Select hyperparameters strictly on val and evaluate all 4 methods on test."""
    var_c = estimate_cohort_variance(train_var)
    results: Dict[str, Dict] = {
        "select_metric": select_metric,
        "cohort_var_range": [float(np.min(var_c)), float(np.max(var_c))],
        "methods": {},
        "grids": {},
    }

    # 1. Standard Cosine
    val_std = compute_classification_metrics(
        score_standard_cosine(val_mu, weight, scale), val_labels, num_classes
    )
    test_std = compute_classification_metrics(
        score_standard_cosine(test_mu, weight, scale), test_labels, num_classes
    )
    results["methods"]["standard_cos"] = {
        "best_params": {},
        "val": val_std,
        "test": test_std,
    }

    # 2. Scheme A1 (U-Proj)
    a1_grid: List[Dict] = []
    best_a1 = None
    for alpha in alphas:
        for eta in etas:
            val_m = compute_classification_metrics(
                score_scheme_a1_uproj(val_mu, val_var, var_c, weight, scale, alpha, eta),
                val_labels,
                num_classes,
            )
            test_m = compute_classification_metrics(
                score_scheme_a1_uproj(test_mu, test_var, var_c, weight, scale, alpha, eta),
                test_labels,
                num_classes,
            )
            entry = {
                "params": {"alpha": float(alpha), "eta": float(eta)},
                "val": val_m,
                "test": test_m,
            }
            a1_grid.append(entry)
            if best_a1 is None or val_m[select_metric] > best_a1["val"][select_metric]:
                best_a1 = entry
    results["methods"]["scheme_a1_uproj"] = {
        "best_params": best_a1["params"],
        "val": best_a1["val"],
        "test": best_a1["test"],
    }
    results["grids"]["scheme_a1_uproj"] = a1_grid

    # 3. Scheme A2 (U-COS)
    a2_grid: List[Dict] = []
    best_a2 = None
    for alpha in alphas:
        for eta in etas:
            val_m = compute_classification_metrics(
                score_scheme_a2_ucos(val_mu, val_var, var_c, weight, scale, alpha, eta),
                val_labels,
                num_classes,
            )
            test_m = compute_classification_metrics(
                score_scheme_a2_ucos(test_mu, test_var, var_c, weight, scale, alpha, eta),
                test_labels,
                num_classes,
            )
            entry = {
                "params": {"alpha": float(alpha), "eta": float(eta)},
                "val": val_m,
                "test": test_m,
            }
            a2_grid.append(entry)
            if best_a2 is None or val_m[select_metric] > best_a2["val"][select_metric]:
                best_a2 = entry
    results["methods"]["scheme_a2_ucos"] = {
        "best_params": best_a2["params"],
        "val": best_a2["val"],
        "test": best_a2["test"],
    }
    results["grids"]["scheme_a2_ucos"] = a2_grid

    # 4. Scheme B (Probit)
    b_grid: List[Dict] = []
    best_b = None
    for gamma in gammas:
        for eta in probit_etas:
            val_m = compute_classification_metrics(
                score_scheme_b_probit(
                    val_mu, val_var, var_c, weight, scale, gamma, eta, use_cosine=True
                ),
                val_labels,
                num_classes,
            )
            test_m = compute_classification_metrics(
                score_scheme_b_probit(
                    test_mu, test_var, var_c, weight, scale, gamma, eta, use_cosine=True
                ),
                test_labels,
                num_classes,
            )
            entry = {
                "params": {"gamma": float(gamma), "eta": float(eta)},
                "val": val_m,
                "test": test_m,
            }
            b_grid.append(entry)
            if best_b is None or val_m[select_metric] > best_b["val"][select_metric]:
                best_b = entry
    results["methods"]["scheme_b_probit"] = {
        "best_params": best_b["params"],
        "val": best_b["val"],
        "test": best_b["test"],
    }
    results["grids"]["scheme_b_probit"] = b_grid

    return results
