"""Disagreement monitoring between NN primary prediction and Bayesian IMM."""

from __future__ import annotations

import math

import numpy as np

from isa_mpc.interfaces.config import DisagreementConfig
from isa_mpc.interfaces.contracts import (
    AgentPrediction,
    BehaviorMode,
    DisagreementMetrics,
)


def _mode_distribution_vector(pred: AgentPrediction, mode_order: list[BehaviorMode]) -> np.ndarray:
    vec = np.zeros(len(mode_order), dtype=np.float64)
    idx_map = {m: idx for idx, m in enumerate(mode_order)}
    for mp in pred.modes:
        vec[idx_map[mp.mode_id]] += float(mp.probability)
    total = float(np.sum(vec))
    if total > 0.0:
        vec /= total
    return vec


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """Compute natural-log Jensen-Shannon divergence in [0, ln(2)]."""
    p_safe = np.clip(p, eps, 1.0)
    p_safe /= np.sum(p_safe)
    q_safe = np.clip(q, eps, 1.0)
    q_safe /= np.sum(q_safe)
    m = 0.5 * (p_safe + q_safe)
    kl_pm = float(np.sum(p_safe * np.log(p_safe / m)))
    kl_qm = float(np.sum(q_safe * np.log(q_safe / m)))
    return max(0.0, 0.5 * (kl_pm + kl_qm))


class DisagreementMonitor:
    """Detects statistically meaningful divergence between NN and Bayesian IMM.

    Compares:
    1. Behavior mode belief distribution (JS divergence);
    2. Minimum paired trajectory L2 distance between MAP NN mode and IMM modes;
    3. Peak 2D Mahalanobis distance between MAP NN trajectory and closest IMM mode.
    """

    def __init__(self, config: DisagreementConfig) -> None:
        self.config = config

    def evaluate(
        self,
        nn_pred: AgentPrediction,
        imm_pred: AgentPrediction,
    ) -> DisagreementMetrics:
        # Align horizon length to common prefix
        t_common = min(int(nn_pred.time_grid.size), int(imm_pred.time_grid.size))
        if self.config.eval_horizon_indices is not None:
            eval_steps = [h for h in self.config.eval_horizon_indices if 1 <= h < t_common]
        else:
            eval_steps = list(range(1, t_common))
        if not eval_steps:
            eval_steps = [0]

        # 1. Mode belief JS divergence over union of behavior modes
        all_modes = list(BehaviorMode)
        p_nn = _mode_distribution_vector(nn_pred, all_modes)
        p_imm = _mode_distribution_vector(imm_pred, all_modes)
        js_div = jensen_shannon_divergence(p_nn, p_imm)

        # 2. Best-matched trajectory distance from NN MAP mode to any IMM mode with p >= 0.05
        nn_map = max(nn_pred.modes, key=lambda m: m.probability)
        nn_xy = nn_map.pos_2d_mean()[eval_steps]
        nn_cov = nn_map.pos_2d_cov()[eval_steps]

        candidate_imm = [m for m in imm_pred.modes if m.probability >= 0.05] or list(imm_pred.modes)

        best_l2 = math.inf
        best_maha = math.inf
        for im in candidate_imm:
            im_xy = im.pos_2d_mean()[eval_steps]
            im_cov = im.pos_2d_cov()[eval_steps]
            diffs = nn_xy - im_xy
            l2_max = float(np.max(np.linalg.norm(diffs, axis=-1)))
            if l2_max < best_l2:
                best_l2 = l2_max

            maha_steps = []
            for s_idx in range(len(eval_steps)):
                cov_sum = 0.5 * (nn_cov[s_idx] + im_cov[s_idx])
                cov_sum = 0.5 * (cov_sum + cov_sum.T) + 1e-4 * np.eye(2)
                d_vec = diffs[s_idx]
                maha_sq = float(d_vec @ np.linalg.solve(cov_sum, d_vec))
                maha_steps.append(math.sqrt(max(maha_sq, 0.0)))
            maha_peak = float(np.max(maha_steps))
            if maha_peak < best_maha:
                best_maha = maha_peak

        reasons = []
        if js_div > self.config.js_divergence_threshold:
            reasons.append(f"js={js_div:.3f}>{self.config.js_divergence_threshold:.3f}")
        if best_l2 > self.config.traj_l2_threshold_m:
            reasons.append(f"l2={best_l2:.2f}m>{self.config.traj_l2_threshold_m:.2f}m")
        if best_maha > self.config.mahalanobis_threshold:
            reasons.append(f"maha={best_maha:.2f}>{self.config.mahalanobis_threshold:.2f}")

        triggered = len(reasons) > 0
        return DisagreementMetrics(
            mode_js_divergence=js_div,
            min_traj_l2_m=best_l2,
            mahalanobis_distance=best_maha,
            triggered=triggered,
            reason="; ".join(reasons),
        )
