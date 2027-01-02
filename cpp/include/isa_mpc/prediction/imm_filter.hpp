#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>

#include "isa_mpc/core/math_types.hpp"

namespace isa_mpc {

enum class BehaviorMode : int {
  LANE_KEEPING = 0,
  LANE_CHANGE_LEFT = 1,
  LANE_CHANGE_RIGHT = 2,
  ACCELERATION = 3,
  DECELERATION = 4,
  YIELDING = 5,
  UNKNOWN_OOD = 6,
};

constexpr std::size_t kNumModes = 7;

inline const char* behavior_mode_name(BehaviorMode m) noexcept {
  switch (m) {
    case BehaviorMode::LANE_KEEPING: return "lane_keeping";
    case BehaviorMode::LANE_CHANGE_LEFT: return "lane_change_left";
    case BehaviorMode::LANE_CHANGE_RIGHT: return "lane_change_right";
    case BehaviorMode::ACCELERATION: return "acceleration";
    case BehaviorMode::DECELERATION: return "deceleration";
    case BehaviorMode::YIELDING: return "yielding";
    case BehaviorMode::UNKNOWN_OOD: return "unknown_ood";
  }
  return "unknown";
}

enum class PredictionStatus : int {
  OK = 0,
  DEGRADED_FALLBACK = 1,
  DISAGREEMENT_DETECTED = 2,
  REACHABLE_ONLY = 3,
  INVALID = 4,
};

struct AgentState {
  std::string agent_id;
  double timestamp = 0.0;
  int frame_id = 0;
  double x = 0.0;
  double y = 0.0;
  double yaw = 0.0;
  double vx = 0.0;
  double vy = 0.0;
  double ax = 0.0;
  double ay = 0.0;
  double length = 4.5;
  double width = 1.9;
  std::optional<int> lane_id;

  Vec6 as_6d() const noexcept { return {x, vx, ax, y, vy, ay}; }
  Vec3 as_obs_3d() const noexcept { return {x, vx, y}; }
};

struct IMMConfig {
  double dt = 0.32;
  int horizon_steps = 25;
  std::vector<double> lane_centers{1.875, 5.625, 9.375};
  std::vector<double> lane_bounds{0.0, 3.75, 7.5, 11.25};
  std::vector<std::optional<double>> speed_limits{65.0 / 3.6, 90.0 / 3.6, 90.0 / 3.6};
  double validity_duration_s = 0.64;

  std::array<double, 2> k_lon_nominal{0.25, 0.70};
  std::array<double, 3> k_lat_nominal{0.18, 0.85, 1.35};
  double accel_target_mps2 = 1.5;
  double decel_target_mps2 = -2.5;
  double yield_speed_ratio = 0.65;

  Vec6 q_diag_nominal{0.15, 0.25, 0.20, 0.05, 0.08, 0.05};
  Vec6 q_diag_lane_change{0.20, 0.30, 0.25, 0.18, 0.25, 0.15};
  Vec6 q_diag_ood{1.50, 2.50, 2.00, 1.00, 1.50, 1.00};
  Vec3 r_obs_diag{0.04, 0.09, 0.04};
  Vec6 init_cov_diag{0.25, 0.50, 0.50, 0.15, 0.25, 0.25};

  double self_transition_prob = 0.82;
  double min_transition_prob = 0.005;
  double ood_transition_prob = 0.02;
  double likelihood_temperature = 1.0;
  double prior_cost_weight = 0.0;
  double cov_reg_eps = 1e-6;
  double max_observation_age_s = 1.0;
};

struct ModePrediction {
  BehaviorMode mode_id = BehaviorMode::LANE_KEEPING;
  double probability = 0.0;
  std::vector<Vec6> trajectory;   // length T = horizon + 1
  std::vector<Mat6> covariance;   // length T = horizon + 1
  bool validity = true;

  Mat2 pos_2d_cov(std::size_t k) const noexcept {
    Mat2 c;
    c(0, 0) = covariance[k](0, 0);
    c(0, 1) = covariance[k](0, 3);
    c(1, 0) = covariance[k](3, 0);
    c(1, 1) = covariance[k](3, 3);
    return c;
  }
};

struct AgentPrediction {
  std::string agent_id;
  double prediction_timestamp = 0.0;
  double valid_until_timestamp = 0.0;
  std::vector<double> time_grid;
  PredictionStatus status = PredictionStatus::OK;
  std::vector<ModePrediction> modes;
  std::vector<ModePrediction> auxiliary_imm_modes;

  bool is_expired(double now) const noexcept { return now > valid_until_timestamp; }
};

class BayesianIMMFilter {
 public:
  explicit BayesianIMMFilter(IMMConfig config = IMMConfig{});

  void initialize(const AgentState& state);
  AgentPrediction update_and_predict(const AgentState& state);

  const std::array<double, kNumModes>& mode_probabilities() const noexcept { return mu_; }

 private:
  struct ModeDynamics {
    BehaviorMode mode;
    Mat6 f_mat;
    Vec6 e_vec;
    Mat6 q_filter;
    Mat6 q_predict;
    int target_lane_idx;
  };

  int resolve_lane_index(double y) const noexcept;
  ModeDynamics build_mode_dynamics(BehaviorMode mode, int cur_lane, double cur_vx) const;
  std::array<std::array<double, kNumModes>, kNumModes> build_transition_matrix(int cur_lane) const noexcept;

  IMMConfig config_;
  bool initialized_ = false;
  std::string agent_id_;
  double last_timestamp_ = -1e30;
  std::array<double, kNumModes> mu_{};
  std::array<Vec6, kNumModes> x_hat_{};
  std::array<Mat6, kNumModes> p_hat_{};
};

}  // namespace isa_mpc
