#pragma once

#include <optional>
#include <string>
#include <vector>

#include "isa_mpc/core/math_types.hpp"
#include "isa_mpc/occupancy/polygon_occupancy.hpp"

namespace isa_mpc {

struct EgoGeometryConfig {
  double length_m = 4.80;
  double width_m = 1.90;
  double wheelbase_m = 2.85;
  double front_overhang_m = 0.95;
  double rear_overhang_m = 1.00;
  double max_steer_angle_rad = 0.60;
  double localization_margin_m = 0.15;
  double control_tracking_margin_m = 0.10;

  double rear_axle_to_front_bumper_m() const noexcept { return wheelbase_m + front_overhang_m; }
  double total_margin_m() const noexcept { return localization_margin_m + control_tracking_margin_m; }
};

struct EgoPose {
  double timestamp = 0.0;
  double x = 0.0;
  double y = 0.0;
  double psi = 0.0;
  double v_mps = 0.0;
  double delta_rad = 0.0;
  double yaw_rate = 0.0;
  double ax_mps2 = 0.0;
  double ay_mps2 = 0.0;
};

struct EgoDynamicsConfig {
  double mass_kg = 1850.0;
  double iz_kgm2 = 3200.0;
  double lf_m = 1.35;
  double lr_m = 1.50;
  double c_alpha_front = 95000.0;
  double c_alpha_rear = 105000.0;
  double steer_time_constant_s = 0.08;
  double max_steer_rate_radps = 0.60;
  double brake_reaction_time_s = 0.15;
  double max_service_decel_mps2 = 8.0;
  double max_accel_mps2 = 3.5;
  double max_speed_mps = 33.33;
  double max_highway_ay_ratio_mu = 0.65;
  double max_yaw_rate_radps = 0.85;
  double max_sideslip_rad = 0.18;

  double fz_front_n() const noexcept { return mass_kg * kGravity * (lr_m / (lf_m + lr_m)); }
  double fz_rear_n() const noexcept { return mass_kg * kGravity * (lf_m / (lf_m + lr_m)); }
};

struct DynamicEgoState {
  double timestamp = 0.0;
  double x = 0.0;
  double y = 0.0;
  double psi = 0.0;
  double vx = 0.0;
  double vy = 0.0;
  double r = 0.0;
  double delta = 0.0;
  double ax = 0.0;
  double ay = 0.0;

  EgoPose to_ego_pose() const noexcept {
    return {timestamp, x, y, psi, vx, delta, r, ax, ay};
  }
};

struct DynamicFeasibilityReport {
  bool feasible = true;
  double mu_friction = 0.85;
  double max_abs_ay_mps2 = 0.0;
  double ay_limit_mps2 = 0.0;
  double max_abs_yaw_rate_radps = 0.0;
  bool stability_risk = false;
  double max_available_decel_mps2 = 0.0;
  double min_stopping_distance_m = 0.0;
  std::vector<std::string> violations;
};

Polygon2D compute_ego_polygon(const EgoPose& pose, const EgoGeometryConfig& geom,
                              bool include_margins = true);

class KinematicBicycleModel {
 public:
  explicit KinematicBicycleModel(EgoGeometryConfig geom = EgoGeometryConfig{}) : geom_(geom) {}

  EgoPose step(const EgoPose& pose, double v_mps, double delta_rad, double dt) const noexcept;
  std::vector<EgoPose> rollout(const EgoPose& initial_pose,
                               const std::vector<double>& speeds_mps,
                               const std::vector<double>& steers_rad,
                               double dt) const;

 private:
  Vec3 rhs(const Vec3& state, double v, double delta) const noexcept;
  EgoGeometryConfig geom_;
};

class DynamicBicycleModel {
 public:
  DynamicBicycleModel(EgoGeometryConfig geom = EgoGeometryConfig{},
                      EgoDynamicsConfig dyn = EgoDynamicsConfig{})
      : geom_(geom), dyn_(dyn) {}

  DynamicEgoState step(const DynamicEgoState& state, double ax_cmd, double delta_cmd,
                       double dt, double mu_friction = 0.85, int substeps = 8) const noexcept;
  std::vector<DynamicEgoState> rollout(const DynamicEgoState& initial_state,
                                       const std::vector<double>& ax_cmds,
                                       const std::vector<double>& delta_cmds,
                                       double dt, double mu_friction = 0.85) const;

  std::pair<double, double> min_stopping_distance(double v_mps, double mu_friction = 0.85) const noexcept;
  DynamicFeasibilityReport check_dynamic_feasibility(const std::vector<EgoPose>& trajectory,
                                                     double mu_friction = 0.85) const;

  const EgoDynamicsConfig& dyn_config() const noexcept { return dyn_; }

 private:
  static double saturated_tire_force(double alpha, double c_alpha, double fz, double mu) noexcept;
  void compute_accelerations(double vx, double vy, double r, double delta, double ax_cmd,
                             double mu, double& ax_out, double& vy_dot, double& r_dot,
                             double& ay_out) const noexcept;

  EgoGeometryConfig geom_;
  EgoDynamicsConfig dyn_;
};

struct EgoSweptEnvelope {
  std::vector<double> time_grid;
  std::vector<EgoPose> poses;
  std::vector<Polygon2D> ego_polygons;
  std::vector<Polygon2D> ego_swept_hulls;
  std::vector<AABB2D> swept_aabbs;
};

struct InteractionSafetyReport {
  bool is_safe = true;
  bool any_collision = false;
  double min_clearance_m = 1e6;
  std::optional<double> earliest_conflict_time_s;
  double recommended_max_speed_mps = 0.0;
  DynamicFeasibilityReport dynamic_report;
  std::vector<std::string> failure_reasons;
};

class SweptEnvelopeBuilder {
 public:
  explicit SweptEnvelopeBuilder(EgoGeometryConfig geom = EgoGeometryConfig{}) : geom_(geom) {}
  EgoSweptEnvelope build(const std::vector<EgoPose>& poses, bool include_margins = true) const;

 private:
  EgoGeometryConfig geom_;
};

class InteractionSafetyEvaluator {
 public:
  InteractionSafetyEvaluator(EgoGeometryConfig geom = EgoGeometryConfig{},
                             DynamicBicycleModel dyn = DynamicBicycleModel{},
                             double min_safe_clearance_m = 0.45)
      : geom_(geom), dyn_(dyn), min_safe_clearance_m_(min_safe_clearance_m) {}

  InteractionSafetyReport evaluate(const EgoSweptEnvelope& envelope,
                                   const std::vector<SafetyOccupancy>& occupancies,
                                   double now,
                                   double mu_friction = 0.85,
                                   std::optional<double> y_min_curb = std::nullopt,
                                   std::optional<double> y_max_curb = std::nullopt) const;

 private:
  EgoGeometryConfig geom_;
  DynamicBicycleModel dyn_;
  double min_safe_clearance_m_;
};

}  // namespace isa_mpc
