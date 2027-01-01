"""Mathematical unit tests for BayesianIMMFilter (regression guards for G1-01, G1-07, G1-10)."""

from __future__ import annotations

import math

import numpy as np

from isa_mpc.interfaces.config import IMMConfig
from isa_mpc.interfaces.contracts import AgentState, BehaviorMode, CoordinateFrame
from isa_mpc.prediction.dynamics import build_ergodic_transition_matrix, resolve_lane_index
from isa_mpc.prediction.imm_filter import BayesianIMMFilter


def _mk_state(k: int, x: float, vx: float, y: float, vy: float = 0.0, ax: float = 0.0, dt: float = 0.32) -> AgentState:
    return AgentState(
        agent_id="SV_TEST",
        agent_class="car",
        timestamp=round(k * dt, 6),
        frame_id=k,
        coordinate_frame=CoordinateFrame.MAP_ENU,
        x=x,
        y=y,
        yaw=math.atan2(vy, max(vx, 1e-3)),
        vx=vx,
        vy=vy,
        ax=ax,
        ay=0.0,
        yaw_rate=0.0,
        length=4.3,
        width=1.8,
    )


def test_g1_01_imm_covariance_mixing_exact_identity() -> None:
    """Regression guard for G1-01: len(p_bar)==n_modes and exact spread-of-means covariance."""
    cfg = IMMConfig(modes=(BehaviorMode.LANE_KEEPING, BehaviorMode.LANE_CHANGE_LEFT, BehaviorMode.DECELERATION))
    imm = BayesianIMMFilter(cfg)

    mu_prev = np.array([0.5, 0.3, 0.2], dtype=np.float64)
    pi = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.2, 0.7, 0.1],
            [0.1, 0.2, 0.7],
        ],
        dtype=np.float64,
    )
    x_prev = [
        np.array([10.0, 20.0, 0.0, 1.875, 0.0, 0.0]),
        np.array([12.0, 21.0, 0.2, 3.200, 1.0, 0.1]),
        np.array([9.0, 16.0, -2.0, 1.875, 0.0, 0.0]),
    ]
    p_prev = [np.eye(6) * 1.5, np.eye(6) * 2.5, np.eye(6) * 3.0]

    c, x_bar, p_bar = imm.mix_moments(mu_prev, x_prev, p_prev, pi)
    assert len(c) == 3
    assert len(x_bar) == 3
    assert len(p_bar) == 3  # Original bug produced len=21!

    # Brute-force reference check for every target mode i
    for i in range(3):
        c_ref = float(np.dot(mu_prev, pi[:, i]))
        w = (pi[:, i] * mu_prev) / c_ref
        mean_ref = sum(w[j] * x_prev[j] for j in range(3))
        cov_ref = sum(
            w[j] * (p_prev[j] + np.outer(x_prev[j] - mean_ref, x_prev[j] - mean_ref))
            for j in range(3)
        )
        np.testing.assert_allclose(c[i], c_ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(x_bar[i], mean_ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(p_bar[i], cov_ref, rtol=1e-6, atol=1e-6)
        # Spread-of-means must strictly exceed weighted average of covariances alone
        weighted_p_only = sum(w[j] * p_prev[j] for j in range(3))
        assert np.trace(p_bar[i]) > np.trace(weighted_p_only)


def test_g1_07_log_domain_anti_underflow_and_joseph_psd() -> None:
    """Extreme outlier observation must NOT cause exp underflow 0/0 NaN or non-PSD covariance."""
    cfg = IMMConfig(rng_seed=7)
    imm = BayesianIMMFilter(cfg)

    for k in range(5):
        imm.update_and_predict(_mk_state(k, x=20.0 * k * 0.32, vx=20.0, y=5.625))

    # Inject huge 200 m outlier jump (would underflow exp(-0.5*d^2) to 0.0 in linear space)
    pred = imm.update_and_predict(_mk_state(5, x=260.0, vx=35.0, y=9.375))
    pred.validate()
    probs = imm.mode_probabilities
    assert np.all(np.isfinite(probs))
    assert abs(float(np.sum(probs)) - 1.0) < 1e-9
    # UNKNOWN_OOD (high Q) should absorb the massive surprise and become dominant
    ood_idx = cfg.modes.index(BehaviorMode.UNKNOWN_OOD)
    assert probs[ood_idx] > 0.5

    for cov in imm.mode_covariances:
        assert np.allclose(cov, cov.T, atol=1e-8)
        assert float(np.min(np.linalg.eigvalsh(cov))) > 0.0


def test_ergodic_transition_and_lane_boundary_clamping() -> None:
    cfg = IMMConfig()
    pi = build_ergodic_transition_matrix(cfg.modes, current_lane_idx=0, n_lanes=3, config=cfg)
    assert np.all(pi > 0.0)
    np.testing.assert_allclose(np.sum(pi, axis=1), np.ones(len(cfg.modes)), atol=1e-12)
    # Out-of-road negative y safely clamps to lane 0 (fixes Priority_Sort raw-float bug)
    assert resolve_lane_index(-1.2, cfg.lane_bounds) == 0
    assert resolve_lane_index(3.75, cfg.lane_bounds) == 0
    assert resolve_lane_index(5.625, cfg.lane_bounds) == 1
    assert resolve_lane_index(15.0, cfg.lane_bounds) == 2


def test_imm_identifies_deceleration_and_lane_change() -> None:
    cfg = IMMConfig(rng_seed=123)

    # Hard braking track -> DECELERATION / YIELDING probability should exceed LANE_KEEPING
    imm_brake = BayesianIMMFilter(cfg)
    x, vx = 0.0, 25.0
    for k in range(12):
        ax = -2.5 if k >= 2 else 0.0
        imm_brake.update_and_predict(_mk_state(k, x=x, vx=vx, y=5.625, ax=ax))
        x += vx * cfg.dt + 0.5 * ax * (cfg.dt ** 2)
        vx = max(0.0, vx + ax * cfg.dt)
    p_map = {m: float(imm_brake.mode_probabilities[i]) for i, m in enumerate(cfg.modes)}
    assert p_map[BehaviorMode.DECELERATION] > p_map[BehaviorMode.ACCELERATION]
    assert (p_map[BehaviorMode.DECELERATION] + p_map[BehaviorMode.YIELDING]) > p_map[BehaviorMode.LANE_KEEPING]

    # Left lane change track (y: 1.875 -> 5.625) -> LANE_CHANGE_LEFT should dominate LANE_CHANGE_RIGHT
    imm_lc = BayesianIMMFilter(cfg)
    for k in range(10):
        u = min(max((k - 1) / 8.0, 0.0), 1.0)
        y = 1.875 + 3.75 * u
        vy = 3.75 / (8.0 * cfg.dt) if 1 <= k <= 8 else 0.0
        imm_lc.update_and_predict(_mk_state(k, x=20.0 * k * cfg.dt, vx=20.0, y=y, vy=vy))
    p_lc = {m: float(imm_lc.mode_probabilities[i]) for i, m in enumerate(cfg.modes)}
    assert p_lc[BehaviorMode.LANE_CHANGE_LEFT] > p_lc[BehaviorMode.LANE_CHANGE_RIGHT]
