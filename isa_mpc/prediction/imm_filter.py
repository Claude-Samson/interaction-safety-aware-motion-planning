"""Mathematically corrected Bayesian IMM multi-modal behavior filter.

Directly fixes all G1 mathematical defects found in original ``IAIMM_KF.py``:
- G1-01: Exact IMM state & spread-of-means covariance mixing (one P_bar per mode).
- G1-07: Ergodic transition matrix, Cholesky-based log-likelihood, log-sum-exp
  posterior normalization (no underflow NaN), Joseph-form PSD covariance update.
- G1-10: Pure Bayesian observation likelihood by default (no ActPse cancelling
  pseudo-observation); explicit temperature scaling ``tau`` for calibration.
- G1-11: Propagates full 6x6 (including x-y cross-covariance) per mode.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from isa_mpc.interfaces.config import IMMConfig
from isa_mpc.interfaces.contracts import (
    AgentPrediction,
    AgentState,
    BehaviorMode,
    ConfidenceSemantics,
    CovarianceSemantics,
    ModePrediction,
    PredictionSource,
    PredictionStatus,
)
from isa_mpc.prediction.dynamics import (
    ModeDynamics,
    build_ergodic_transition_matrix,
    build_mode_dynamics,
    resolve_lane_index,
)
from isa_mpc.uncertainty.parameter_sampling import (
    ParameterSampleSet,
    estimate_trajectory_covariance_2d,
)


_H_OBS = np.array(
    [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)


def _symmetrize_spd(mat: np.ndarray, eps: float) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals = np.linalg.eigvalsh(sym)
    min_eig = float(np.min(eigvals))
    if min_eig < eps:
        sym = sym + (eps - min_eig) * np.eye(sym.shape[0], dtype=np.float64)
    return sym


def _log_gaussian_likelihood(innov: np.ndarray, s_mat: np.ndarray, reg_eps: float) -> float:
    """Compute log N(innov; 0, s_mat) stably via Cholesky decomposition."""
    d = innov.shape[0]
    s_spd = _symmetrize_spd(s_mat, reg_eps)
    chol = np.linalg.cholesky(s_spd)
    log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
    sol = np.linalg.solve(chol, innov)
    maha_sq = float(np.dot(sol, sol))
    return -0.5 * (d * math.log(2.0 * math.pi) + log_det + maha_sq)


def _log_softmax(log_weights: np.ndarray) -> np.ndarray:
    shift = float(np.max(log_weights))
    exps = np.exp(log_weights - shift)
    total = float(np.sum(exps))
    if total <= 0.0 or not math.isfinite(total):
        return np.full_like(log_weights, 1.0 / log_weights.size)
    return exps / total


class BayesianIMMFilter:
    """Independent per-agent Bayesian IMM filter & multi-modal predictor."""

    def __init__(
        self,
        config: IMMConfig,
        rng: Optional[np.random.Generator] = None,
        parameter_sample_sets: Optional[dict[BehaviorMode, ParameterSampleSet]] = None,
    ) -> None:
        config.validate()
        self.config = config
        self.modes = config.modes
        self.n_modes = len(self.modes)
        self.rng = rng if rng is not None else np.random.default_rng(config.rng_seed)
        self.parameter_sample_sets = parameter_sample_sets or {}

        self._initialized = False
        self._agent_id: Optional[str] = None
        self._last_timestamp: float = -math.inf
        self._mu: np.ndarray = np.full(self.n_modes, 1.0 / self.n_modes, dtype=np.float64)
        self._x_hat: list[np.ndarray] = []
        self._p_hat: list[np.ndarray] = []

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def mode_probabilities(self) -> np.ndarray:
        return self._mu.copy()

    @property
    def mode_states(self) -> list[np.ndarray]:
        return [x.copy() for x in self._x_hat]

    @property
    def mode_covariances(self) -> list[np.ndarray]:
        return [p.copy() for p in self._p_hat]

    def initialize(self, state: AgentState) -> None:
        state.validate()
        x0 = state.as_6d_vector()
        p0 = np.diag(np.asarray(self.config.init_cov_diag, dtype=np.float64))
        if state.state_covariance is not None and state.covariance_semantics == CovarianceSemantics.FULL_STATE_6D:
            p0 = _symmetrize_spd(np.asarray(state.state_covariance, dtype=np.float64), self.config.cov_reg_eps)

        self._agent_id = state.agent_id
        self._last_timestamp = float(state.timestamp)

        # Mild prior favoring LANE_KEEPING at t=0, positive everywhere
        mu0 = np.full(self.n_modes, 0.5 / max(self.n_modes - 1, 1), dtype=np.float64)
        for idx, m in enumerate(self.modes):
            if m == BehaviorMode.LANE_KEEPING:
                mu0[idx] = 0.5
        mu0 /= np.sum(mu0)
        self._mu = mu0
        self._x_hat = [x0.copy() for _ in range(self.n_modes)]
        self._p_hat = [p0.copy() for _ in range(self.n_modes)]
        self._initialized = True

    def mix_moments(
        self,
        mu_prev: np.ndarray,
        x_prev: list[np.ndarray],
        p_prev: list[np.ndarray],
        pi_mat: np.ndarray,
    ) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        """Exact IMM Step 1: mixing probabilities, states, and spread-of-means covariances.

        Explicitly exposed as a public method so unit tests can assert exact
        mathematical identity (regression guard for G1-01).
        """
        n_m = self.n_modes
        c = mu_prev @ pi_mat  # c[i] = sum_j mu_prev[j] * pi[j, i]
        c = np.maximum(c, 1e-15)
        c /= np.sum(c)

        x_bar: list[np.ndarray] = []
        p_bar: list[np.ndarray] = []

        for i in range(n_m):
            w_ji = (pi_mat[:, i] * mu_prev) / c[i]
            w_ji /= np.sum(w_ji)
            mean_i = np.zeros(6, dtype=np.float64)
            for j in range(n_m):
                mean_i += w_ji[j] * x_prev[j]
            x_bar.append(mean_i)

            cov_i = np.zeros((6, 6), dtype=np.float64)
            for j in range(n_m):
                diff = (x_prev[j] - mean_i).reshape(6, 1)
                cov_i += w_ji[j] * (p_prev[j] + diff @ diff.T)
            # CRITICAL (G1-01 fix): append ONCE per target mode i, OUTSIDE the j loop
            p_bar.append(_symmetrize_spd(cov_i, self.config.cov_reg_eps))

        return c, x_bar, p_bar

    def _rollout_mode(
        self,
        x_post: np.ndarray,
        p_post: np.ndarray,
        dyn: ModeDynamics,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Propagate mode mean (T, 6) and full covariance (T, 6, 6) over horizon."""
        h_steps = self.config.horizon_steps
        t_len = h_steps + 1
        traj = np.empty((t_len, 6), dtype=np.float64)
        covs = np.empty((t_len, 6, 6), dtype=np.float64)

        cur_x = x_post.copy()
        cur_p = _symmetrize_spd(p_post, self.config.cov_reg_eps)
        traj[0] = cur_x
        covs[0] = cur_p

        f_mat = dyn.f_mat
        e_vec = dyn.e_vec
        q_pred = dyn.q_predict

        for step in range(1, t_len):
            cur_x = f_mat @ cur_x + e_vec
            # Clamp longitudinal speed >= 0 for physical realism on deceleration/yield
            if cur_x[1] < 0.0:
                cur_x[1] = 0.0
                cur_x[2] = max(cur_x[2], 0.0)
            cur_p = _symmetrize_spd(f_mat @ cur_p @ f_mat.T + q_pred, self.config.cov_reg_eps)
            traj[step] = cur_x
            covs[step] = cur_p

        if self.config.use_parameter_sampling and dyn.mode in self.parameter_sample_sets:
            sample_set = self.parameter_sample_sets[dyn.mode]
            y_ref = float(self.config.lane_centers[dyn.target_lane_idx])
            _, cov_xy_samp = estimate_trajectory_covariance_2d(
                x_ini_6d=x_post,
                vx_ref=dyn.target_speed_mps,
                y_ref=y_ref,
                sample_set=sample_set,
                dt=self.config.dt,
                horizon_steps=h_steps,
                k_sampling=self.config.k_sampling,
                rng=self.rng,
                cov_reg_eps=self.config.cov_reg_eps,
            )
            idx_xy = np.array([0, 3])
            for step in range(1, t_len):
                # Add epistemic parameter uncertainty covariance onto aleatoric process covariance
                covs[step][np.ix_(idx_xy, idx_xy)] += cov_xy_samp[step]
                covs[step] = _symmetrize_spd(covs[step], self.config.cov_reg_eps)

        return traj, covs

    def update_and_predict(
        self,
        state: AgentState,
        ego_plan: Optional[np.ndarray] = None,
    ) -> AgentPrediction:
        """Run one Bayesian IMM update step and return a contract-validated AgentPrediction."""
        state.validate()
        if not self._initialized or self._agent_id != state.agent_id:
            self.initialize(state)
            is_first_step = True
        else:
            dt_obs = float(state.timestamp) - self._last_timestamp
            if dt_obs < -1e-9 or dt_obs > self.config.max_observation_age_s:
                # Re-initialize cleanly on non-monotonic or stale gap rather than silently corrupting state
                self.initialize(state)
                is_first_step = True
            else:
                is_first_step = False

        self._last_timestamp = float(state.timestamp)
        cur_lane = (
            state.lane_id
            if state.lane_id is not None and 0 <= state.lane_id < len(self.config.lane_centers)
            else resolve_lane_index(state.y, self.config.lane_bounds)
        )
        n_lanes = len(self.config.lane_centers)
        pi_mat = build_ergodic_transition_matrix(self.modes, cur_lane, n_lanes, self.config)

        # Build mode dynamics at current state
        dynamics_list = [
            build_mode_dynamics(m, cur_lane, state.vx, self.config, ego_plan=ego_plan)
            for m in self.modes
        ]

        if is_first_step:
            x_post_list = [x.copy() for x in self._x_hat]
            p_post_list = [p.copy() for p in self._p_hat]
            mu_post = self._mu.copy()
        else:
            c, x_bar, p_bar = self.mix_moments(self._mu, self._x_hat, self._p_hat, pi_mat)
            z_k = state.as_obs_3d()
            r_mat = np.diag(np.asarray(self.config.r_obs_diag, dtype=np.float64))
            i6 = np.eye(6, dtype=np.float64)

            x_post_list = []
            p_post_list = []
            log_post_unnorm = np.empty(self.n_modes, dtype=np.float64)

            for i, dyn in enumerate(dynamics_list):
                # Predict
                x_pred = dyn.f_mat @ x_bar[i] + dyn.e_vec
                p_pred = _symmetrize_spd(
                    dyn.f_mat @ p_bar[i] @ dyn.f_mat.T + dyn.q_filter,
                    self.config.cov_reg_eps,
                )
                # Innovation
                innov = z_k - _H_OBS @ x_pred
                s_mat = _symmetrize_spd(_H_OBS @ p_pred @ _H_OBS.T + r_mat, self.config.cov_reg_eps)

                # Kalman gain via linear solve (more stable than explicit pinv)
                k_gain = np.linalg.solve(s_mat, _H_OBS @ p_pred).T
                x_post = x_pred + k_gain @ innov
                # Joseph stabilized covariance update (G1-07 fix)
                ikh = i6 - k_gain @ _H_OBS
                p_post = _symmetrize_spd(
                    ikh @ p_pred @ ikh.T + k_gain @ r_mat @ k_gain.T,
                    self.config.cov_reg_eps,
                )
                x_post_list.append(x_post)
                p_post_list.append(p_post)

                # Log-domain likelihood with temperature scaling (G1-07, G1-10)
                log_lik = _log_gaussian_likelihood(innov, s_mat, self.config.cov_reg_eps)
                prior_penalty = 0.0
                if self.config.prior_cost_weight > 0.0:
                    y_ref = float(self.config.lane_centers[dyn.target_lane_idx])
                    prior_penalty = self.config.prior_cost_weight * (
                        0.1 * (x_post[2] ** 2)
                        + 0.3 * (x_post[5] ** 2)
                        + 0.05 * ((y_ref - x_post[3]) ** 2)
                    )
                log_post_unnorm[i] = (
                    math.log(max(float(c[i]), 1e-300))
                    + (log_lik / self.config.likelihood_temperature)
                    - prior_penalty
                )

            mu_post = _log_softmax(log_post_unnorm)

        self._mu = mu_post
        self._x_hat = x_post_list
        self._p_hat = p_post_list

        # Multi-step multi-modal rollout
        time_grid = np.arange(self.config.horizon_steps + 1, dtype=np.float64) * self.config.dt
        mode_preds: list[ModePrediction] = []
        for i, dyn in enumerate(dynamics_list):
            traj, covs = self._rollout_mode(x_post_list[i], p_post_list[i], dyn)
            mode_preds.append(
                ModePrediction(
                    mode_id=dyn.mode,
                    probability=float(mu_post[i]),
                    trajectory=traj,
                    covariance=covs,
                    covariance_semantics=CovarianceSemantics.FULL_STATE_6D,
                    validity=True,
                    is_calibrated=self.config.is_calibrated,
                )
            )

        conf_sem = (
            ConfidenceSemantics.PROBABILISTIC_CALIBRATED
            if self.config.is_calibrated
            else ConfidenceSemantics.UNCALIBRATED_SCORE
        )
        pred = AgentPrediction(
            agent_id=state.agent_id,
            prediction_timestamp=float(state.timestamp),
            valid_until_timestamp=float(state.timestamp) + self.config.validity_duration_s,
            time_grid=time_grid,
            coordinate_frame=state.coordinate_frame,
            prediction_source=PredictionSource.BAYESIAN_IMM,
            prediction_status=PredictionStatus.OK,
            confidence_semantics=conf_sem,
            modes=tuple(mode_preds),
        )
        pred.validate()
        return pred
