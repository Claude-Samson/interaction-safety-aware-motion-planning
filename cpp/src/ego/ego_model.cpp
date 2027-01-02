#include "isa_mpc/ego/ego_model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace isa_mpc {

Polygon2D compute_ego_polygon(const EgoPose& pose, const EgoGeometryConfig& geom,
                              bool include_margins) {
  const double m = include_margins ? geom.total_margin_m() : 0.0;
  const double x_min = -geom.rear_overhang_m - m;
  const double x_max = geom.wheelbase_m + geom.front_overhang_m + m;
  const double hw = 0.5 * geom.width_m + m;
  const double c = std::cos(pose.psi);
  const double s = std::sin(pose.psi);

  const Vec2 local[4] = {{x_min, -hw}, {x_max, -hw}, {x_max, hw}, {x_min, hw}};
  Polygon2D out(4);
  for (int i = 0; i < 4; ++i) {
    out[i] = {pose.x + local[i].x * c - local[i].y * s,
              pose.y + local[i].x * s + local[i].y * c};
  }
  return out;
}

Vec3 KinematicBicycleModel::rhs(const Vec3& state, double v, double delta) const noexcept {
  const double dc = std::clamp(delta, -geom_.max_steer_angle_rad, geom_.max_steer_angle_rad);
  const double psi_dot = (v / geom_.wheelbase_m) * std::tan(dc);
  return {v * std::cos(state[2]), v * std::sin(state[2]), psi_dot};
}

EgoPose KinematicBicycleModel::step(const EgoPose& pose, double v_mps, double delta_rad,
                                    double dt) const noexcept {
  const Vec3 y = {pose.x, pose.y, pose.psi};
  const Vec3 k1 = rhs(y, v_mps, delta_rad);
  const Vec3 k2 = rhs({y[0] + 0.5 * dt * k1[0], y[1] + 0.5 * dt * k1[1], y[2] + 0.5 * dt * k1[2]},
                      v_mps, delta_rad);
  const Vec3 k3 = rhs({y[0] + 0.5 * dt * k2[0], y[1] + 0.5 * dt * k2[1], y[2] + 0.5 * dt * k2[2]},
                      v_mps, delta_rad);
  const Vec3 k4 = rhs({y[0] + dt * k3[0], y[1] + dt * k3[1], y[2] + dt * k3[2]},
                      v_mps, delta_rad);

  const double dc = std::clamp(delta_rad, -geom_.max_steer_angle_rad, geom_.max_steer_angle_rad);
  const double r = k1[2];
  const double ax = (v_mps - pose.v_mps) / std::max(dt, 1e-6);
  return {
      pose.timestamp + dt,
      y[0] + (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
      y[1] + (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
      wrap_angle(y[2] + (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])),
      v_mps,
      dc,
      r,
      ax,
      v_mps * r,
  };
}

std::vector<EgoPose> KinematicBicycleModel::rollout(const EgoPose& initial_pose,
                                                    const std::vector<double>& speeds_mps,
                                                    const std::vector<double>& steers_rad,
                                                    double dt) const {
  if (speeds_mps.size() != steers_rad.size()) {
    throw std::invalid_argument("speeds_mps and steers_rad size mismatch");
  }
  std::vector<EgoPose> poses;
  poses.reserve(speeds_mps.size() + 1);
  poses.push_back(initial_pose);
  EgoPose cur = initial_pose;
  for (std::size_t i = 0; i < speeds_mps.size(); ++i) {
    cur = step(cur, speeds_mps[i], steers_rad[i], dt);
    poses.push_back(cur);
  }
  return poses;
}

double DynamicBicycleModel::saturated_tire_force(double alpha, double c_alpha, double fz,
                                                 double mu) noexcept {
  const double f_max = std::max(mu * fz, 1.0);
  return -f_max * std::tanh((c_alpha * alpha) / f_max);
}

void DynamicBicycleModel::compute_accelerations(double vx, double vy, double r, double delta,
                                                double ax_cmd, double mu,
                                                double& ax_out, double& vy_dot, double& r_dot,
                                                double& ay_out) const noexcept {
  const double a_brake_max = std::min(dyn_.max_service_decel_mps2, 0.90 * std::max(mu, 0.05) * kGravity);
  ax_out = std::clamp(ax_cmd, -a_brake_max, dyn_.max_accel_mps2);

  if (std::abs(vx) < 2.0) {
    const double r_kin = (vx / geom_.wheelbase_m) * std::tan(delta);
    r_dot = (r_kin - r) / 0.05;
    vy_dot = -vy / 0.05;
    ay_out = vx * r_kin;
    return;
  }

  const double vx_safe = std::max(std::abs(vx), 2.0);
  const double alpha_f = std::atan2(vy + dyn_.lf_m * r, vx_safe) - delta;
  const double alpha_r = std::atan2(vy - dyn_.lr_m * r, vx_safe);

  const double fy_f = saturated_tire_force(alpha_f, dyn_.c_alpha_front, dyn_.fz_front_n(), mu);
  const double fy_r = saturated_tire_force(alpha_r, dyn_.c_alpha_rear, dyn_.fz_rear_n(), mu);

  const double cd = std::cos(delta);
  vy_dot = (fy_f * cd + fy_r) / dyn_.mass_kg - vx_safe * r;
  r_dot = (dyn_.lf_m * fy_f * cd - dyn_.lr_m * fy_r) / dyn_.iz_kgm2;
  ay_out = vy_dot + vx_safe * r;
}

DynamicEgoState DynamicBicycleModel::step(const DynamicEgoState& state, double ax_cmd,
                                          double delta_cmd, double dt, double mu_friction,
                                          int substeps) const noexcept {
  const int n_sub = std::max(substeps, 1);
  const double sub_dt = dt / static_cast<double>(n_sub);

  double x = state.x, y = state.y, psi = state.psi;
  double vx = state.vx, vy = state.vy, r = state.r;
  double delta = state.delta;
  double ax_last = state.ax, ay_last = state.ay;
  const double delta_tgt = std::clamp(delta_cmd, -geom_.max_steer_angle_rad, geom_.max_steer_angle_rad);

  for (int s = 0; s < n_sub; ++s) {
    const double delta_dot = std::clamp((delta_tgt - delta) / dyn_.steer_time_constant_s,
                                        -dyn_.max_steer_rate_radps, dyn_.max_steer_rate_radps);
    double ax_a, vy_dot, r_dot, ay_a;
    compute_accelerations(vx, vy, r, delta, ax_cmd, mu_friction, ax_a, vy_dot, r_dot, ay_a);

    const double vx_m = std::max(0.0, vx + 0.5 * sub_dt * ax_a);
    const double vy_m = vy + 0.5 * sub_dt * vy_dot;
    const double r_m = r + 0.5 * sub_dt * r_dot;
    const double psi_m = wrap_angle(psi + 0.5 * sub_dt * r);
    const double delta_m = delta + 0.5 * sub_dt * delta_dot;

    double ax_m, vy_dot_m, r_dot_m, ay_m;
    compute_accelerations(vx_m, vy_m, r_m, delta_m, ax_cmd, mu_friction, ax_m, vy_dot_m, r_dot_m, ay_m);

    const double vy_rear = vy_m - dyn_.lr_m * r_m;
    const double cm = std::cos(psi_m);
    const double sm = std::sin(psi_m);
    x += sub_dt * (vx_m * cm - vy_rear * sm);
    y += sub_dt * (vx_m * sm + vy_rear * cm);
    psi = wrap_angle(psi + sub_dt * r_m);
    vx = std::max(0.0, vx + sub_dt * ax_m);
    vy += sub_dt * vy_dot_m;
    r += sub_dt * r_dot_m;
    delta = std::clamp(delta + sub_dt * delta_dot, -geom_.max_steer_angle_rad, geom_.max_steer_angle_rad);
    ax_last = ax_m;
    ay_last = ay_m;
  }

  return {state.timestamp + dt, x, y, psi, vx, vy, r, delta, ax_last, ay_last};
}

std::vector<DynamicEgoState> DynamicBicycleModel::rollout(
    const DynamicEgoState& initial_state, const std::vector<double>& ax_cmds,
    const std::vector<double>& delta_cmds, double dt, double mu_friction) const {
  if (ax_cmds.size() != delta_cmds.size()) {
    throw std::invalid_argument("ax_cmds and delta_cmds size mismatch");
  }
  std::vector<DynamicEgoState> out;
  out.reserve(ax_cmds.size() + 1);
  out.push_back(initial_state);
  DynamicEgoState cur = initial_state;
  for (std::size_t i = 0; i < ax_cmds.size(); ++i) {
    cur = step(cur, ax_cmds[i], delta_cmds[i], dt, mu_friction);
    out.push_back(cur);
  }
  return out;
}

std::pair<double, double> DynamicBicycleModel::min_stopping_distance(double v_mps,
                                                                     double mu_friction) const noexcept {
  const double v = std::max(v_mps, 0.0);
  const double a_max = std::min(dyn_.max_service_decel_mps2,
                                0.90 * std::max(mu_friction, 0.05) * kGravity);
  const double d_stop = v * dyn_.brake_reaction_time_s + (v * v) / (2.0 * a_max);
  return {a_max, d_stop};
}

DynamicFeasibilityReport DynamicBicycleModel::check_dynamic_feasibility(
    const std::vector<EgoPose>& trajectory, double mu_friction) const {
  if (trajectory.empty()) throw std::invalid_argument("empty trajectory");

  double max_v = 0.0, max_ay = 0.0, max_r = 0.0;
  for (const auto& p : trajectory) {
    max_v = std::max(max_v, std::abs(p.v_mps));
    max_ay = std::max(max_ay, std::abs(p.ay_mps2));
    max_r = std::max(max_r, std::abs(p.yaw_rate));
  }
  const double ay_lim = dyn_.max_highway_ay_ratio_mu * std::max(mu_friction, 0.05) * kGravity;
  const auto [a_brake_max, d_stop] = min_stopping_distance(trajectory[0].v_mps, mu_friction);

  DynamicFeasibilityReport rep;
  rep.mu_friction = mu_friction;
  rep.max_abs_ay_mps2 = max_ay;
  rep.ay_limit_mps2 = ay_lim;
  rep.max_abs_yaw_rate_radps = max_r;
  rep.max_available_decel_mps2 = a_brake_max;
  rep.min_stopping_distance_m = d_stop;

  if (max_v > dyn_.max_speed_mps + 1e-3) rep.violations.push_back("speed_exceeded");
  if (max_ay > ay_lim) {
    rep.violations.push_back("ego_ay_exceeded");
    rep.stability_risk = true;
  }
  if (max_r > dyn_.max_yaw_rate_radps) {
    rep.violations.push_back("yaw_rate_exceeded");
    rep.stability_risk = true;
  }
  rep.feasible = rep.violations.empty();
  return rep;
}

EgoSweptEnvelope SweptEnvelopeBuilder::build(const std::vector<EgoPose>& poses,
                                             bool include_margins) const {
  if (poses.size() < 2) throw std::invalid_argument("SweptEnvelopeBuilder requires >= 2 poses");
  const std::size_t t_len = poses.size();
  EgoSweptEnvelope env;
  env.poses = poses;
  env.time_grid.resize(t_len);
  env.ego_polygons.resize(t_len);
  env.ego_swept_hulls.resize(t_len);
  env.swept_aabbs.resize(t_len);

  const double t0 = poses[0].timestamp;
  for (std::size_t i = 0; i < t_len; ++i) {
    env.time_grid[i] = poses[i].timestamp - t0;
    env.ego_polygons[i] = compute_ego_polygon(poses[i], geom_, include_margins);
  }
  for (std::size_t i = 0; i < t_len; ++i) {
    if (i + 1 < t_len) {
      env.ego_swept_hulls[i] = swept_convex_hull(env.ego_polygons[i], env.ego_polygons[i + 1]);
    } else {
      env.ego_swept_hulls[i] = env.ego_polygons[i];
    }
    env.swept_aabbs[i] = polygon_aabb(env.ego_swept_hulls[i]);
  }
  return env;
}

InteractionSafetyReport InteractionSafetyEvaluator::evaluate(
    const EgoSweptEnvelope& envelope,
    const std::vector<SafetyOccupancy>& occupancies,
    double now,
    double mu_friction,
    std::optional<double> y_min_curb,
    std::optional<double> y_max_curb) const {
  InteractionSafetyReport rep;
  for (const auto& occ : occupancies) {
    if (!occ.validity || now > occ.valid_until_timestamp) {
      rep.failure_reasons.push_back("expired_or_invalid_occupancy:" + occ.agent_id);
    }
  }

  rep.dynamic_report = dyn_.check_dynamic_feasibility(envelope.poses, mu_friction);
  if (!rep.dynamic_report.feasible) {
    for (const auto& v : rep.dynamic_report.violations) rep.failure_reasons.push_back(v);
  }

  if (y_min_curb.has_value() || y_max_curb.has_value()) {
    for (std::size_t i = 0; i < envelope.swept_aabbs.size(); ++i) {
      if ((y_min_curb.has_value() && envelope.swept_aabbs[i].min_y < y_min_curb.value()) ||
          (y_max_curb.has_value() && envelope.swept_aabbs[i].max_y > y_max_curb.value())) {
        rep.failure_reasons.push_back("curb_intrusion");
        break;
      }
    }
  }

  double global_min = std::numeric_limits<double>::infinity();
  const std::size_t t_ego = envelope.poses.size();

  for (const auto& occ : occupancies) {
    const std::size_t t_common = std::min(t_ego, occ.occupancy_polygons.size());
    double min_d = std::numeric_limits<double>::infinity();
    std::optional<std::size_t> first_step;

    for (std::size_t idx = 0; idx < t_common; ++idx) {
      const double bound = std::isfinite(min_d)
                               ? std::max(min_d, min_safe_clearance_m_)
                               : std::numeric_limits<double>::infinity();
      const double d_lb = aabb_min_distance(envelope.swept_aabbs[idx], occ.polygon_aabbs[idx]);
      double step_d = d_lb;
      if (d_lb <= bound) {
        step_d = polygon_min_distance(envelope.ego_swept_hulls[idx],
                                      occ.occupancy_polygons[idx],
                                      bound,
                                      &envelope.swept_aabbs[idx],
                                      &occ.polygon_aabbs[idx]);
      }
      if (step_d < min_d) min_d = step_d;
      if (step_d <= 0.0 && !first_step.has_value()) first_step = idx;
    }

    if (first_step.has_value()) {
      rep.any_collision = true;
      const double ct = envelope.time_grid[first_step.value()];
      if (!rep.earliest_conflict_time_s.has_value() || ct < rep.earliest_conflict_time_s.value()) {
        rep.earliest_conflict_time_s = ct;
      }
      rep.failure_reasons.push_back("collision:" + occ.agent_id);
    } else if (min_d < min_safe_clearance_m_) {
      rep.failure_reasons.push_back("low_clearance:" + occ.agent_id);
    }
    if (min_d < global_min) global_min = min_d;
  }

  rep.min_clearance_m = std::isfinite(global_min) ? global_min : 1e6;
  const double v0 = std::max(envelope.poses[0].v_mps, 0.0);
  if (rep.any_collision && rep.earliest_conflict_time_s.has_value()) {
    const double t_avail = std::max(rep.earliest_conflict_time_s.value() -
                                        dyn_.dyn_config().brake_reaction_time_s,
                                    0.0);
    rep.recommended_max_speed_mps =
        std::min(v0, std::max(0.0, rep.dynamic_report.max_available_decel_mps2 * t_avail * 0.5));
  } else if (global_min < min_safe_clearance_m_) {
    rep.recommended_max_speed_mps = std::max(0.0, v0 * 0.7);
  } else if (!rep.dynamic_report.feasible) {
    const double ratio = std::sqrt(rep.dynamic_report.ay_limit_mps2 /
                                   std::max(rep.dynamic_report.max_abs_ay_mps2, 1e-3));
    rep.recommended_max_speed_mps = std::max(0.0, std::min(v0, v0 * std::min(ratio, 0.9)));
  } else {
    rep.recommended_max_speed_mps = v0;
  }

  rep.is_safe = rep.failure_reasons.empty();
  return rep;
}

}  // namespace isa_mpc
