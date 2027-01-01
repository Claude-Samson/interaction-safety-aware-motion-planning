"""Probability calibration, proper scoring rules, and safety-oriented prediction metrics.

Metrics implemented per v0.1 Spec Section 6.1:
- Accuracy: minADE, minFDE, MAP_ADE, MAP_FDE
- Probabilistic quality: 2D Gaussian Mixture NLL (exact log-sum-exp, no peak distortion)
- Calibration: multi-class Brier Score, Expected Calibration Error (ECE), TemperatureScaler
- Safety representation: GT Coverage @ 95% ellipse (union across modes + auxiliary_imm_modes),
  and False-safe Rate (= 1 - GT Coverage)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from isa_mpc.interfaces.config import CalibrationConfig
from isa_mpc.interfaces.contracts import (
    AgentPrediction,
    ModePrediction,
    PredictionStatus,
)


def chi2_2d_threshold(confidence: float) -> float:
    """Exact quantile of chi-square distribution with df=2: -2 * ln(1 - confidence)."""
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    return -2.0 * math.log(1.0 - confidence)


def _all_risk_modes(pred: AgentPrediction) -> list[ModePrediction]:
    """Return active modes plus auxiliary_imm_modes (risk union on disagreement)."""
    modes = [m for m in pred.modes if m.validity and m.probability > 0.0]
    if pred.auxiliary_imm_modes:
        modes.extend(m for m in pred.auxiliary_imm_modes if m.validity and m.probability > 0.0)
    return modes


def _log_gaussian_2d(diff: np.ndarray, cov: np.ndarray, eps: float = 1e-6) -> float:
    c = 0.5 * (cov + cov.T) + eps * np.eye(2)
    det = float(c[0, 0] * c[1, 1] - c[0, 1] * c[1, 0])
    if det <= 1e-18:
        c = c + 1e-4 * np.eye(2)
        det = float(c[0, 0] * c[1, 1] - c[0, 1] * c[1, 0])
    inv_c = np.array([[c[1, 1], -c[0, 1]], [-c[1, 0], c[0, 0]]], dtype=np.float64) / det
    maha_sq = float(diff @ inv_c @ diff)
    return -0.5 * (2.0 * math.log(2.0 * math.pi) + math.log(det) + maha_sq)


def _mahalanobis_sq_2d(diff: np.ndarray, cov: np.ndarray, eps: float = 1e-6) -> float:
    c = 0.5 * (cov + cov.T) + eps * np.eye(2)
    det = float(c[0, 0] * c[1, 1] - c[0, 1] * c[1, 0])
    if det <= 1e-18:
        c = c + 1e-4 * np.eye(2)
        det = float(c[0, 0] * c[1, 1] - c[0, 1] * c[1, 0])
    inv_c = np.array([[c[1, 1], -c[0, 1]], [-c[1, 0], c[0, 0]]], dtype=np.float64) / det
    return max(0.0, float(diff @ inv_c @ diff))


@dataclass(frozen=True)
class SampleEvalMetrics:
    min_ade: float
    min_fde: float
    map_ade: float
    map_fde: float
    nll: float
    gt_covered_steps: int
    total_eval_steps: int
    brier_score: float
    top_confidence: float
    top_correct: float

    @property
    def gt_coverage(self) -> float:
        return self.gt_covered_steps / max(self.total_eval_steps, 1)

    @property
    def false_safe_rate(self) -> float:
        return 1.0 - self.gt_coverage


def evaluate_prediction_against_gt(
    pred: AgentPrediction,
    gt_xy: np.ndarray,
    confidence_level: float = 0.95,
    mode_prob_floor_for_union: float = 0.05,
    invalid_penalty_m: float = 50.0,
) -> SampleEvalMetrics:
    """Evaluate one AgentPrediction against ground-truth future positions ``gt_xy`` (H, 2).

    ``gt_xy[0]`` corresponds to ``time_grid[1]`` (1 step ahead), ..., ``gt_xy[H-1]`` to
    ``time_grid[H]``. If ``pred.prediction_status == INVALID`` or no valid modes exist,
    all steps count as uncovered (100% false-safe) with explicit penalty.
    """
    gt = np.asarray(gt_xy, dtype=np.float64)
    if gt.ndim != 2 or gt.shape[1] != 2 or gt.shape[0] < 1:
        raise ValueError(f"gt_xy must have shape (H>=1, 2), got {gt.shape}")

    h_avail = min(gt.shape[0], int(pred.time_grid.size) - 1)
    if pred.prediction_status == PredictionStatus.INVALID or len(pred.modes) == 0 or h_avail < 1:
        return SampleEvalMetrics(
            min_ade=invalid_penalty_m,
            min_fde=invalid_penalty_m,
            map_ade=invalid_penalty_m,
            map_fde=invalid_penalty_m,
            nll=50.0,
            gt_covered_steps=0,
            total_eval_steps=max(h_avail, 1),
            brier_score=1.0,
            top_confidence=0.0,
            top_correct=0.0,
        )

    gt_slice = gt[:h_avail]
    primary_modes = list(pred.modes)
    risk_modes = _all_risk_modes(pred)

    # 1. Accuracy (minADE/minFDE over risk union; MAP_ADE/MAP_FDE over primary MAP)
    ades = []
    fdes = []
    for m in risk_modes:
        pred_xy = m.pos_2d_mean()[1 : h_avail + 1]
        dists = np.linalg.norm(pred_xy - gt_slice, axis=-1)
        ades.append(float(np.mean(dists)))
        fdes.append(float(dists[-1]))

    map_mode = max(primary_modes, key=lambda m: m.probability)
    map_dists = np.linalg.norm(map_mode.pos_2d_mean()[1 : h_avail + 1] - gt_slice, axis=-1)
    map_ade = float(np.mean(map_dists))
    map_fde = float(map_dists[-1])

    # 2. Exact 2D Gaussian Mixture NLL averaged over horizon steps
    #    When auxiliary_imm_modes are present (disagreement union), evaluate a 50/50
    #    mixture of the primary and auxiliary distributions so risk union is scored cleanly.
    if pred.auxiliary_imm_modes:
        weighted_modes = [(0.5 * m.probability, m) for m in primary_modes] + [
            (0.5 * m.probability, m) for m in pred.auxiliary_imm_modes
        ]
    else:
        weighted_modes = [(m.probability, m) for m in primary_modes]

    step_nlls = []
    for h in range(h_avail):
        log_terms = []
        for w, m in weighted_modes:
            if w <= 1e-12:
                continue
            mean_h = m.pos_2d_mean()[h + 1]
            cov_h = m.pos_2d_cov()[h + 1]
            log_terms.append(math.log(w) + _log_gaussian_2d(gt_slice[h] - mean_h, cov_h))
        if not log_terms:
            step_nlls.append(50.0)
        else:
            m_max = max(log_terms)
            log_p = m_max + math.log(sum(math.exp(lt - m_max) for lt in log_terms))
            step_nlls.append(min(-log_p, 50.0))
    nll = float(np.mean(step_nlls))

    # 3. GT Coverage @ confidence_level over union of significant modes (p >= floor)
    chi2_thresh = chi2_2d_threshold(confidence_level)
    sig_modes = [m for m in risk_modes if m.probability >= mode_prob_floor_for_union] or risk_modes
    covered = 0
    for h in range(h_avail):
        hit = False
        for m in sig_modes:
            mean_h = m.pos_2d_mean()[h + 1]
            cov_h = m.pos_2d_cov()[h + 1]
            if _mahalanobis_sq_2d(gt_slice[h] - mean_h, cov_h) <= chi2_thresh:
                hit = True
                break
        covered += int(hit)

    # 4. Brier score & top-1 calibration indicator (using oracle closest primary mode as target)
    primary_ades = [
        float(np.mean(np.linalg.norm(m.pos_2d_mean()[1 : h_avail + 1] - gt_slice, axis=-1)))
        for m in primary_modes
    ]
    best_primary_idx = int(np.argmin(primary_ades))
    probs = np.array([m.probability for m in primary_modes], dtype=np.float64)
    probs = probs / max(float(np.sum(probs)), 1e-12)
    one_hot = np.zeros_like(probs)
    one_hot[best_primary_idx] = 1.0
    brier = float(np.sum((probs - one_hot) ** 2))
    top_idx = int(np.argmax(probs))
    top_conf = float(probs[top_idx])
    top_correct = 1.0 if top_idx == best_primary_idx else 0.0

    return SampleEvalMetrics(
        min_ade=min(ades),
        min_fde=min(fdes),
        map_ade=map_ade,
        map_fde=map_fde,
        nll=nll,
        gt_covered_steps=covered,
        total_eval_steps=h_avail,
        brier_score=brier,
        top_confidence=top_conf,
        top_correct=top_correct,
    )


def compute_ece(
    confidences: Sequence[float],
    correctness: Sequence[float],
    num_bins: int = 10,
) -> float:
    """Compute binned Expected Calibration Error (ECE) in [0, 1]."""
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correctness, dtype=np.float64)
    if conf.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    n = float(conf.size)
    for b in range(num_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == num_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(conf[mask]))
            avg_acc = float(np.mean(corr[mask]))
            ece += (count / n) * abs(avg_conf - avg_acc)
    return float(ece)


class TemperatureScaler:
    """Post-hoc temperature scaling calibrator for discrete mode log-probabilities."""

    def __init__(self, config: CalibrationConfig = CalibrationConfig()) -> None:
        self.config = config
        self.temperature: float = 1.0

    @staticmethod
    def _apply(log_probs: np.ndarray, tau: float) -> np.ndarray:
        scaled = log_probs / tau
        shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=-1, keepdims=True)

    def fit(self, log_probs: np.ndarray, target_indices: np.ndarray) -> float:
        """Fit temperature minimizing multi-class NLL on validation mode labels."""
        lp = np.asarray(log_probs, dtype=np.float64)
        tgt = np.asarray(target_indices, dtype=np.int64)
        if lp.ndim != 2 or lp.shape[0] != tgt.shape[0] or lp.shape[0] == 0:
            raise ValueError("Invalid shapes for TemperatureScaler.fit")

        grid = np.geomspace(
            self.config.min_temperature,
            self.config.max_temperature,
            self.config.grid_points,
        )
        best_tau = 1.0
        best_nll = math.inf
        rows = np.arange(lp.shape[0])
        for tau in grid:
            probs = self._apply(lp, float(tau))
            nll = -float(np.mean(np.log(np.clip(probs[rows, tgt], 1e-12, 1.0))))
            if nll < best_nll:
                best_nll = nll
                best_tau = float(tau)
        self.temperature = best_tau
        return best_tau

    def calibrate_probs(self, probs: np.ndarray) -> np.ndarray:
        p = np.asarray(probs, dtype=np.float64)
        lp = np.log(np.clip(p, 1e-12, 1.0))
        return self._apply(lp, self.temperature)
