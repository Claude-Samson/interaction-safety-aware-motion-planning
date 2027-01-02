#pragma once

#include <optional>
#include <string>
#include <vector>

#include "isa_mpc/ego/ego_model.hpp"
#include "isa_mpc/prediction/imm_filter.hpp"
#include "isa_mpc/occupancy/polygon_occupancy.hpp"

namespace isa_mpc {

struct HalfplaneExclusion {
  int step_idx = 0;
  double time_s = 0.0;
  std::string agent_id;
  BehaviorMode mode_id = BehaviorMode::LANE_KEEPING;
  double mode_probability = 0.0;
  Vec2 normal_xy;
  double rhs_m = 0.0;
};

struct MINCOConstraintBundle {
  double timestamp = 0.0;
  double valid_until_timestamp = 0.0;
  std::vector<double> max_speed_profile_mps;
  std::vector<HalfplaneExclusion> halfplanes;
};

class DynamicMINCOAdapter {
 public:
  explicit DynamicMINCOAdapter(EgoGeometryConfig geom = EgoGeometryConfig{},
                               double activation_distance_m = 40.0,
                               double extra_safety_margin_m = 0.45,
                               double default_cruise_limit_mps = 33.33)
      : geom_(geom),
        activation_distance_m_(activation_distance_m),
        extra_safety_margin_m_(extra_safety_margin_m),
        default_cruise_limit_mps_(default_cruise_limit_mps) {}

  MINCOConstraintBundle build_constraints(const std::vector<EgoPose>& ref_poses,
                                          const std::vector<SafetyOccupancy>& occupancies,
                                          double now) const;

 private:
  EgoGeometryConfig geom_;
  double activation_distance_m_;
  double extra_safety_margin_m_;
  double default_cruise_limit_mps_;
};

struct OTMPCCorrectionResult {
  bool was_corrected = false;
  bool correction_succeeded = false;
  double applied_decel_mps2 = 0.0;
  std::vector<EgoPose> trajectory;
  InteractionSafetyReport safety_report;
  std::string reason;
};

class OTMPCAdapter {
 public:
  OTMPCAdapter(EgoGeometryConfig geom = EgoGeometryConfig{},
               DynamicBicycleModel dyn = DynamicBicycleModel{})
      : geom_(geom), dyn_(dyn), env_builder_(geom), evaluator_(geom, dyn) {}

  OTMPCCorrectionResult optimize_or_refine(const DynamicEgoState& initial_state,
                                           const std::vector<EgoPose>& nominal_poses,
                                           const std::vector<double>& nominal_steers_rad,
                                           const std::vector<SafetyOccupancy>& occupancies,
                                           double now,
                                           double mu_friction = 0.85,
                                           std::optional<double> y_min_curb = std::nullopt,
                                           std::optional<double> y_max_curb = std::nullopt) const;

 private:
  EgoGeometryConfig geom_;
  DynamicBicycleModel dyn_;
  SweptEnvelopeBuilder env_builder_;
  InteractionSafetyEvaluator evaluator_;
  std::array<double, 5> decel_fractions_{0.20, 0.40, 0.60, 0.80, 1.0};
};

enum class SafetyAction : int {
  EXECUTE_NOMINAL = 0,
  EXECUTE_OTMPC_CORRECTED = 1,
  TRIGGER_MRM_DECEL_IN_LANE = 2,
  TRIGGER_MRM_EMERGENCY_STOP = 3,
};

inline const char* safety_action_name(SafetyAction a) noexcept {
  switch (a) {
    case SafetyAction::EXECUTE_NOMINAL: return "execute_nominal";
    case SafetyAction::EXECUTE_OTMPC_CORRECTED: return "execute_otmpc_corrected";
    case SafetyAction::TRIGGER_MRM_DECEL_IN_LANE: return "trigger_mrm_decel_in_lane";
    case SafetyAction::TRIGGER_MRM_EMERGENCY_STOP: return "trigger_mrm_emergency_stop";
  }
  return "unknown";
}

struct RuntimeMonitorConfig {
  double deadline_ms = 100.0;
  double emergency_conflict_horizon_s = 1.2;
  double mrm_gentle_decel_ratio = 0.60;
};

struct RuntimeHealthReport {
  bool healthy = true;
  bool deadline_exceeded = false;
  bool expired_inputs = false;
  bool invalid_predictions = false;
  double elapsed_ms = 0.0;
  std::vector<std::string> issues;
};

struct SafetyArbitrationResult {
  SafetyAction action = SafetyAction::EXECUTE_NOMINAL;
  bool mrm_triggered = false;
  std::vector<EgoPose> executed_trajectory;
  RuntimeHealthReport health_report;
  std::vector<std::string> reasons;
};

class GaeaRTSafetyManager {
 public:
  GaeaRTSafetyManager(EgoGeometryConfig geom = EgoGeometryConfig{},
                      DynamicBicycleModel dyn = DynamicBicycleModel{},
                      RuntimeMonitorConfig cfg = RuntimeMonitorConfig{})
      : geom_(geom), dyn_(dyn), cfg_(cfg) {}

  RuntimeHealthReport check_health(const std::vector<AgentPrediction>& predictions,
                                   const std::vector<SafetyOccupancy>& occupancies,
                                   double now,
                                   double elapsed_ms) const;

  SafetyArbitrationResult arbitrate(const DynamicEgoState& initial_state,
                                    const OTMPCCorrectionResult* otmpc_result,
                                    const std::vector<AgentPrediction>& predictions,
                                    const std::vector<SafetyOccupancy>& occupancies,
                                    double now,
                                    double elapsed_ms,
                                    double dt = 0.32,
                                    int horizon_steps = 15,
                                    double mu_friction = 0.85) const;

 private:
  std::vector<EgoPose> generate_mrm(const DynamicEgoState& initial_state, int n_steps,
                                    double dt, double mu_friction, bool emergency) const;

  EgoGeometryConfig geom_;
  DynamicBicycleModel dyn_;
  RuntimeMonitorConfig cfg_;
};

// Multi-agent OpenMP-parallel Layer 1 + Layer 2 batch execution (deterministic agent ordering).
struct MultiAgentBatchResult {
  std::vector<AgentPrediction> predictions;
  std::vector<SafetyOccupancy> occupancies;
  double layer1_ms = 0.0;
  double layer2_ms = 0.0;
};

MultiAgentBatchResult run_multi_agent_layer1_layer2(
    std::vector<BayesianIMMFilter>& filters,
    const std::vector<AgentState>& current_states,
    const MultiModalOccupancyBuilder& occ_builder,
    double now,
    bool enable_parallel = true);

}  // namespace isa_mpc
