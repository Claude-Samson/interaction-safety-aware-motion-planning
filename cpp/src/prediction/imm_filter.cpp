#include "isa_mpc/prediction/imm_filter.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace isa_mpc {
namespace {

constexpr std::array<BehaviorMode, kNumModes> kDefaultModes = {
    BehaviorMode::LANE_KEEPING,
    BehaviorMode::LANE_CHANGE_LEFT,
    BehaviorMode::LANE_CHANGE_RIGHT,
    BehaviorMode::ACCELERATION,
    BehaviorMode::DECELERATION,
    BehaviorMode::YIELDING,
    BehaviorMode::UNKNOWN_OOD,
};

Mat6 diag6(const Vec6& d) noexcept {
  Mat6 m = Mat6::Zero();
  for (std::size_t i = 0; i < 6; ++i) m(i, i) = d[i];
  return m;
}

Mat3 diag3(const Vec3& d) noexcept {
  Mat3 m = Mat3::Zero();
  for (std::size_t i = 0; i < 3; ++i) m(i, i) = d[i];
  return m;
}

Mat6 scale6(const Mat6& m, double s) noexcept {
  Mat6 out;
  for (std::size_t i = 0; i < 36; ++i) out.data[i] = m.data[i] * s;
  return out;
}

void tracking_matrices(double dt, const std::array<double, 2>& k_lon,
                       const std::array<double, 3>& k_lat, double vx_ref, double y_ref,
                       Mat6& f_mat, Vec6& e_vec) noexcept {
  const double kl1 = k_lon[0], kl2 = k_lon[1];
  const double ka1 = k_lat[0], ka2 = k_lat[1], ka3 = k_lat[2];
  const double dt2 = dt * dt;
  const double dt3 = dt2 * dt;

  f_mat = Mat6::Zero();
  f_mat(0, 0) = 1.0; f_mat(0, 1) = dt; f_mat(0, 2) = 0.5 * dt2;
  f_mat(1, 1) = 1.0 - 0.5 * kl1 * dt2; f_mat(1, 2) = dt - 0.5 * kl2 * dt2;
  f_mat(2, 1) = -kl1 * dt; f_mat(2, 2) = 1.0 - kl2 * dt;

  f_mat(3, 3) = 1.0 - ka1 * dt3 / 6.0;
  f_mat(3, 4) = dt - ka2 * dt3 / 6.0;
  f_mat(3, 5) = 0.5 * dt2 - ka3 * dt3 / 6.0;

  f_mat(4, 3) = -0.5 * ka1 * dt2;
  f_mat(4, 4) = 1.0 - 0.5 * ka2 * dt2;
  f_mat(4, 5) = dt - 0.5 * ka3 * dt2;

  f_mat(5, 3) = -ka1 * dt;
  f_mat(5, 4) = -ka2 * dt;
  f_mat(5, 5) = 1.0 - ka3 * dt;

  e_vec = {
      0.0,
      0.5 * kl1 * dt2 * vx_ref,
      kl1 * dt * vx_ref,
      (dt3 / 6.0) * ka1 * y_ref,
      0.5 * dt2 * ka1 * y_ref,
      dt * ka1 * y_ref,
  };
}

void constant_accel_tracking_matrices(double dt, const std::array<double, 3>& k_lat,
                                      double a_target, double y_ref,
                                      Mat6& f_mat, Vec6& e_vec) noexcept {
  const double ka1 = k_lat[0], ka2 = k_lat[1], ka3 = k_lat[2];
  const double dt2 = dt * dt;
  const double dt3 = dt2 * dt;
  const double alpha = std::clamp(0.8 * dt, 0.05, 0.95);

  f_mat = Mat6::Zero();
  f_mat(0, 0) = 1.0; f_mat(0, 1) = dt; f_mat(0, 2) = 0.5 * dt2;
  f_mat(1, 1) = 1.0; f_mat(1, 2) = dt;
  f_mat(2, 2) = 1.0 - alpha;

  f_mat(3, 3) = 1.0 - ka1 * dt3 / 6.0;
  f_mat(3, 4) = dt - ka2 * dt3 / 6.0;
  f_mat(3, 5) = 0.5 * dt2 - ka3 * dt3 / 6.0;

  f_mat(4, 3) = -0.5 * ka1 * dt2;
  f_mat(4, 4) = 1.0 - 0.5 * ka2 * dt2;
  f_mat(4, 5) = dt - 0.5 * ka3 * dt2;

  f_mat(5, 3) = -ka1 * dt;
  f_mat(5, 4) = -ka2 * dt;
  f_mat(5, 5) = 1.0 - ka3 * dt;

  e_vec = {
      0.0,
      0.0,
      alpha * a_target,
      (dt3 / 6.0) * ka1 * y_ref,
      0.5 * dt2 * ka1 * y_ref,
      dt * ka1 * y_ref,
  };
}

void ood_random_walk_matrices(double dt, Mat6& f_mat, Vec6& e_vec) noexcept {
  const double dt2 = dt * dt;
  f_mat = Mat6::Zero();
  f_mat(0, 0) = 1.0; f_mat(0, 1) = dt; f_mat(0, 2) = 0.5 * dt2;
  f_mat(1, 1) = 1.0; f_mat(1, 2) = dt;
  f_mat(2, 2) = 0.85;
  f_mat(3, 3) = 1.0; f_mat(3, 4) = dt; f_mat(3, 5) = 0.5 * dt2;
  f_mat(4, 4) = 1.0; f_mat(4, 5) = dt;
  f_mat(5, 5) = 0.85;
  e_vec = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
}

double log_gaussian_likelihood_3d(const Vec3& innov, const Mat3& s_mat, double reg_eps) noexcept {
  const Mat3 s_spd = symmetrize_spd<3>(s_mat, reg_eps);
  Mat3 chol;
  if (!cholesky3(s_spd, chol)) return -1e6;
  const double log_det = 2.0 * (std::log(chol(0, 0)) + std::log(chol(1, 1)) + std::log(chol(2, 2)));
  const Vec3 sol = forward_solve3(chol, innov);
  const double maha_sq = sol[0] * sol[0] + sol[1] * sol[1] + sol[2] * sol[2];
  return -0.5 * (3.0 * std::log(2.0 * kPi) + log_det + maha_sq);
}

std::array<double, kNumModes> log_softmax(const std::array<double, kNumModes>& lw) noexcept {
  double mx = lw[0];
  for (std::size_t i = 1; i < kNumModes; ++i) mx = std::max(mx, lw[i]);
  std::array<double, kNumModes> out{};
  double sum = 0.0;
  for (std::size_t i = 0; i < kNumModes; ++i) {
    out[i] = std::exp(lw[i] - mx);
    sum += out[i];
  }
  if (!(sum > 0.0) || !std::isfinite(sum)) {
    out.fill(1.0 / static_cast<double>(kNumModes));
    return out;
  }
  for (double& v : out) v /= sum;
  return out;
}

}  // namespace

BayesianIMMFilter::BayesianIMMFilter(IMMConfig config) : config_(std::move(config)) {
  mu_.fill(1.0 / static_cast<double>(kNumModes));
}

int BayesianIMMFilter::resolve_lane_index(double y) const noexcept {
  const int n_lanes = static_cast<int>(config_.lane_bounds.size()) - 1;
  if (n_lanes <= 1) return 0;
  for (int idx = 0; idx < n_lanes; ++idx) {
    if (idx == n_lanes - 1 || y <= config_.lane_bounds[idx + 1]) return idx;
  }
  return n_lanes - 1;
}

BayesianIMMFilter::ModeDynamics BayesianIMMFilter::build_mode_dynamics(
    BehaviorMode mode, int cur_lane, double cur_vx) const {
  const int n_lanes = static_cast<int>(config_.lane_centers.size());
  cur_lane = std::clamp(cur_lane, 0, n_lanes - 1);

  auto lane_cruise_speed = [&](int lane_idx) -> double {
    const auto& lim = config_.speed_limits[lane_idx];
    if (!lim.has_value()) return std::max(0.0, cur_vx);
    const double lf = lim.value();
    return std::max(0.0, std::min(std::max(cur_vx, 0.5 * lf), lf * 1.15));
  };

  const double v_cruise = lane_cruise_speed(cur_lane);
  const Mat6 q_nom = diag6(config_.q_diag_nominal);
  const Mat6 q_lc = diag6(config_.q_diag_lane_change);
  const Mat6 q_ood = diag6(config_.q_diag_ood);

  Mat6 f_mat;
  Vec6 e_vec;

  switch (mode) {
    case BehaviorMode::LANE_KEEPING: {
      tracking_matrices(config_.dt, config_.k_lon_nominal, config_.k_lat_nominal,
                        v_cruise, config_.lane_centers[cur_lane], f_mat, e_vec);
      return {mode, f_mat, e_vec, q_nom, q_nom, cur_lane};
    }
    case BehaviorMode::LANE_CHANGE_LEFT: {
      const int tgt = std::min(cur_lane + 1, n_lanes - 1);
      tracking_matrices(config_.dt, config_.k_lon_nominal, config_.k_lat_nominal,
                        lane_cruise_speed(tgt), config_.lane_centers[tgt], f_mat, e_vec);
      Mat6 q_c = q_lc;
      q_c(0, 3) = 0.04;
      q_c(3, 0) = 0.04;
      return {mode, f_mat, e_vec, q_c, q_c, tgt};
    }
    case BehaviorMode::LANE_CHANGE_RIGHT: {
      const int tgt = std::max(cur_lane - 1, 0);
      tracking_matrices(config_.dt, config_.k_lon_nominal, config_.k_lat_nominal,
                        lane_cruise_speed(tgt), config_.lane_centers[tgt], f_mat, e_vec);
      Mat6 q_c = q_lc;
      q_c(0, 3) = -0.04;
      q_c(3, 0) = -0.04;
      return {mode, f_mat, e_vec, q_c, q_c, tgt};
    }
    case BehaviorMode::ACCELERATION: {
      constant_accel_tracking_matrices(config_.dt, config_.k_lat_nominal,
                                       config_.accel_target_mps2,
                                       config_.lane_centers[cur_lane], f_mat, e_vec);
      const Mat6 q_a = scale6(q_nom, 1.25);
      return {mode, f_mat, e_vec, q_a, q_a, cur_lane};
    }
    case BehaviorMode::DECELERATION: {
      constant_accel_tracking_matrices(config_.dt, config_.k_lat_nominal,
                                       config_.decel_target_mps2,
                                       config_.lane_centers[cur_lane], f_mat, e_vec);
      const Mat6 q_d = scale6(q_nom, 1.5);
      return {mode, f_mat, e_vec, q_d, q_d, cur_lane};
    }
    case BehaviorMode::YIELDING: {
      const double v_yield = std::max(0.0, cur_vx * config_.yield_speed_ratio);
      tracking_matrices(config_.dt, {0.45, 0.90}, config_.k_lat_nominal,
                        v_yield, config_.lane_centers[cur_lane], f_mat, e_vec);
      const Mat6 q_y = scale6(q_nom, 1.3);
      return {mode, f_mat, e_vec, q_y, q_y, cur_lane};
    }
    case BehaviorMode::UNKNOWN_OOD: {
      ood_random_walk_matrices(config_.dt, f_mat, e_vec);
      return {mode, f_mat, e_vec, q_ood, q_ood, cur_lane};
    }
  }
  ood_random_walk_matrices(config_.dt, f_mat, e_vec);
  return {BehaviorMode::UNKNOWN_OOD, f_mat, e_vec, q_ood, q_ood, cur_lane};
}

std::array<std::array<double, kNumModes>, kNumModes>
BayesianIMMFilter::build_transition_matrix(int cur_lane) const noexcept {
  const int n_lanes = static_cast<int>(config_.lane_centers.size());
  std::array<std::array<double, kNumModes>, kNumModes> pi{};

  for (std::size_t j = 0; j < kNumModes; ++j) {
    const BehaviorMode m_from = kDefaultModes[j];
    double row_sum = 0.0;
    for (std::size_t i = 0; i < kNumModes; ++i) {
      const BehaviorMode m_to = kDefaultModes[i];
      double val = config_.min_transition_prob;
      if (i == j) {
        val = config_.self_transition_prob;
      } else if (m_to == BehaviorMode::UNKNOWN_OOD) {
        val = config_.ood_transition_prob;
      } else if (m_from == BehaviorMode::UNKNOWN_OOD) {
        val = (1.0 - config_.self_transition_prob) / static_cast<double>(kNumModes - 1);
      } else if (m_to == BehaviorMode::LANE_CHANGE_LEFT && cur_lane >= n_lanes - 1) {
        val = config_.min_transition_prob;
      } else if (m_to == BehaviorMode::LANE_CHANGE_RIGHT && cur_lane <= 0) {
        val = config_.min_transition_prob;
      } else {
        val = std::max(config_.min_transition_prob, 0.03);
      }
      pi[j][i] = val;
      row_sum += val;
    }
    for (std::size_t i = 0; i < kNumModes; ++i) pi[j][i] /= row_sum;
  }
  return pi;
}

void BayesianIMMFilter::initialize(const AgentState& state) {
  const Vec6 x0 = state.as_6d();
  const Mat6 p0 = diag6(config_.init_cov_diag);

  agent_id_ = state.agent_id;
  last_timestamp_ = state.timestamp;

  double sum = 0.0;
  for (std::size_t i = 0; i < kNumModes; ++i) {
    mu_[i] = (kDefaultModes[i] == BehaviorMode::LANE_KEEPING)
                 ? 0.5
                 : (0.5 / static_cast<double>(kNumModes - 1));
    sum += mu_[i];
  }
  for (double& v : mu_) v /= sum;

  for (std::size_t i = 0; i < kNumModes; ++i) {
    x_hat_[i] = x0;
    p_hat_[i] = p0;
  }
  initialized_ = true;
}

AgentPrediction BayesianIMMFilter::update_and_predict(const AgentState& state) {
  bool is_first = false;
  if (!initialized_ || agent_id_ != state.agent_id) {
    initialize(state);
    is_first = true;
  } else {
    const double dt_obs = state.timestamp - last_timestamp_;
    if (dt_obs < -1e-9 || dt_obs > config_.max_observation_age_s) {
      initialize(state);
      is_first = true;
    }
  }
  last_timestamp_ = state.timestamp;

  const int n_lanes = static_cast<int>(config_.lane_centers.size());
  const int cur_lane =
      (state.lane_id.has_value() && state.lane_id.value() >= 0 && state.lane_id.value() < n_lanes)
          ? state.lane_id.value()
          : resolve_lane_index(state.y);

  const auto pi_mat = build_transition_matrix(cur_lane);
  std::array<ModeDynamics, kNumModes> dyn_list = {
      build_mode_dynamics(kDefaultModes[0], cur_lane, state.vx),
      build_mode_dynamics(kDefaultModes[1], cur_lane, state.vx),
      build_mode_dynamics(kDefaultModes[2], cur_lane, state.vx),
      build_mode_dynamics(kDefaultModes[3], cur_lane, state.vx),
      build_mode_dynamics(kDefaultModes[4], cur_lane, state.vx),
      build_mode_dynamics(kDefaultModes[5], cur_lane, state.vx),
      build_mode_dynamics(kDefaultModes[6], cur_lane, state.vx),
  };

  if (!is_first) {
    // IMM Step 1: exact moment mixing (G1-01 compliant)
    std::array<double, kNumModes> c{};
    double c_sum = 0.0;
    for (std::size_t i = 0; i < kNumModes; ++i) {
      double ci = 0.0;
      for (std::size_t j = 0; j < kNumModes; ++j) ci += mu_[j] * pi_mat[j][i];
      c[i] = std::max(ci, 1e-15);
      c_sum += c[i];
    }
    for (double& v : c) v /= c_sum;

    std::array<Vec6, kNumModes> x_bar{};
    std::array<Mat6, kNumModes> p_bar{};
    for (std::size_t i = 0; i < kNumModes; ++i) {
      std::array<double, kNumModes> w_ji{};
      double w_sum = 0.0;
      for (std::size_t j = 0; j < kNumModes; ++j) {
        w_ji[j] = (pi_mat[j][i] * mu_[j]) / c[i];
        w_sum += w_ji[j];
      }
      for (double& w : w_ji) w /= w_sum;

      Vec6 mean_i{};
      for (std::size_t j = 0; j < kNumModes; ++j) {
        for (std::size_t r = 0; r < 6; ++r) mean_i[r] += w_ji[j] * x_hat_[j][r];
      }
      x_bar[i] = mean_i;

      Mat6 cov_i = Mat6::Zero();
      for (std::size_t j = 0; j < kNumModes; ++j) {
        Vec6 diff{};
        for (std::size_t r = 0; r < 6; ++r) diff[r] = x_hat_[j][r] - mean_i[r];
        for (std::size_t r = 0; r < 6; ++r) {
          for (std::size_t col = 0; col < 6; ++col) {
            cov_i(r, col) += w_ji[j] * (p_hat_[j](r, col) + diff[r] * diff[col]);
          }
        }
      }
      p_bar[i] = symmetrize_spd<6>(cov_i, config_.cov_reg_eps);
    }

    // Observation matrix H = [[1,0,0,0,0,0], [0,1,0,0,0,0], [0,0,0,1,0,0]]
    Mat3x6 h_obs = Mat3x6::Zero();
    h_obs(0, 0) = 1.0;
    h_obs(1, 1) = 1.0;
    h_obs(2, 3) = 1.0;
    const Mat6x3 ht_obs = transpose(h_obs);
    const Mat3 r_mat = diag3(config_.r_obs_diag);
    const Mat6 i6 = Mat6::Identity();
    const Vec3 z_k = state.as_obs_3d();

    std::array<Vec6, kNumModes> x_post_list{};
    std::array<Mat6, kNumModes> p_post_list{};
    std::array<double, kNumModes> log_post{};

    for (std::size_t i = 0; i < kNumModes; ++i) {
      const auto& dyn = dyn_list[i];
      Vec6 x_pred = matvec(dyn.f_mat, x_bar[i]);
      for (std::size_t r = 0; r < 6; ++r) x_pred[r] += dyn.e_vec[r];

      const Mat6 ft = transpose(dyn.f_mat);
      const Mat6 p_pred = symmetrize_spd<6>(
          matadd(matmul(matmul(dyn.f_mat, p_bar[i]), ft), dyn.q_filter), config_.cov_reg_eps);

      // Innovation & S = H P H^T + R
      const Vec3 hx = {x_pred[0], x_pred[1], x_pred[3]};
      const Vec3 innov = {z_k[0] - hx[0], z_k[1] - hx[1], z_k[2] - hx[2]};
      const Mat3x6 hp = matmul(h_obs, p_pred);
      const Mat3 s_mat = symmetrize_spd<3>(matadd(matmul(hp, ht_obs), r_mat), config_.cov_reg_eps);

      // Solve S * K^T = H * P_pred column-by-column via 3x3 Cholesky
      Mat3 s_chol;
      cholesky3(s_mat, s_chol);
      Mat6x3 k_gain = Mat6x3::Zero();
      for (std::size_t col = 0; col < 6; ++col) {
        const Vec3 rhs = {hp(0, col), hp(1, col), hp(2, col)};
        const Vec3 y_sol = forward_solve3(s_chol, rhs);
        const Vec3 x_sol = backward_solve3(s_chol, y_sol);
        k_gain(col, 0) = x_sol[0];
        k_gain(col, 1) = x_sol[1];
        k_gain(col, 2) = x_sol[2];
      }

      const Vec6 k_innov = matvec(k_gain, innov);
      Vec6 x_post{};
      for (std::size_t r = 0; r < 6; ++r) x_post[r] = x_pred[r] + k_innov[r];

      // Joseph stabilized covariance update
      const Mat6 ikh = matsub(i6, matmul(k_gain, h_obs));
      const Mat6 p_post = symmetrize_spd<6>(
          matadd(matmul(matmul(ikh, p_pred), transpose(ikh)),
                 matmul(matmul(k_gain, r_mat), transpose(k_gain))),
          config_.cov_reg_eps);

      x_post_list[i] = x_post;
      p_post_list[i] = p_post;

      const double log_lik = log_gaussian_likelihood_3d(innov, s_mat, config_.cov_reg_eps);
      double prior_pen = 0.0;
      if (config_.prior_cost_weight > 0.0) {
        const double y_ref = config_.lane_centers[dyn.target_lane_idx];
        const double dy = y_ref - x_post[3];
        prior_pen = config_.prior_cost_weight *
                    (0.1 * x_post[2] * x_post[2] + 0.3 * x_post[5] * x_post[5] + 0.05 * dy * dy);
      }
      log_post[i] = std::log(std::max(c[i], 1e-300)) +
                    (log_lik / config_.likelihood_temperature) - prior_pen;
    }

    mu_ = log_softmax(log_post);
    x_hat_ = x_post_list;
    p_hat_ = p_post_list;
  }

  // Multi-step multi-modal rollout
  const std::size_t t_len = static_cast<std::size_t>(config_.horizon_steps) + 1;
  AgentPrediction pred;
  pred.agent_id = state.agent_id;
  pred.prediction_timestamp = state.timestamp;
  pred.valid_until_timestamp = state.timestamp + config_.validity_duration_s;
  pred.status = PredictionStatus::OK;
  pred.time_grid.resize(t_len);
  for (std::size_t k = 0; k < t_len; ++k) pred.time_grid[k] = static_cast<double>(k) * config_.dt;

  pred.modes.resize(kNumModes);
  for (std::size_t i = 0; i < kNumModes; ++i) {
    const auto& dyn = dyn_list[i];
    const Mat6 ft = transpose(dyn.f_mat);
    ModePrediction mp;
    mp.mode_id = dyn.mode;
    mp.probability = mu_[i];
    mp.validity = true;
    mp.trajectory.resize(t_len);
    mp.covariance.resize(t_len);

    Vec6 cur_x = x_hat_[i];
    Mat6 cur_p = symmetrize_spd<6>(p_hat_[i], config_.cov_reg_eps);
    mp.trajectory[0] = cur_x;
    mp.covariance[0] = cur_p;

    for (std::size_t step = 1; step < t_len; ++step) {
      Vec6 nxt_x = matvec(dyn.f_mat, cur_x);
      for (std::size_t r = 0; r < 6; ++r) nxt_x[r] += dyn.e_vec[r];
      if (nxt_x[1] < 0.0) {
        nxt_x[1] = 0.0;
        nxt_x[2] = std::max(nxt_x[2], 0.0);
      }
      cur_x = nxt_x;
      cur_p = symmetrize_spd<6>(
          matadd(matmul(matmul(dyn.f_mat, cur_p), ft), dyn.q_predict), config_.cov_reg_eps);
      mp.trajectory[step] = cur_x;
      mp.covariance[step] = cur_p;
    }
    pred.modes[i] = std::move(mp);
  }
  return pred;
}

}  // namespace isa_mpc
