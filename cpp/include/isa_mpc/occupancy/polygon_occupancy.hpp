#pragma once

#include <limits>
#include <string>
#include <vector>

#include "isa_mpc/prediction/imm_filter.hpp"
#include "isa_mpc/core/math_types.hpp"

namespace isa_mpc {

using Polygon2D = std::vector<Vec2>;

struct AABB2D {
  double min_x = 0.0;
  double min_y = 0.0;
  double max_x = 0.0;
  double max_y = 0.0;
};

Polygon2D convex_hull_2d(std::vector<Vec2> pts);
Polygon2D oriented_box_polygon(double cx, double cy, double yaw, double length, double width);
Polygon2D ellipse_polygon_2d(const Mat2& cov_2d, double confidence = 0.95,
                             double extra_margin_m = 0.0, int num_vertices = 8);
Polygon2D inflate_vehicle_with_covariance(double cx, double cy, double yaw,
                                          double length, double width,
                                          const Mat2& cov_2d, double confidence = 0.95,
                                          double extra_margin_m = 0.0, int ellipse_vertices = 8);
Polygon2D swept_convex_hull(const Polygon2D& poly_t, const Polygon2D& poly_next);

AABB2D polygon_aabb(const Polygon2D& poly) noexcept;
double aabb_min_distance(const AABB2D& a, const AABB2D& b) noexcept;
bool polygons_intersect(const Polygon2D& a, const Polygon2D& b,
                        const AABB2D* aabb_a = nullptr, const AABB2D* aabb_b = nullptr,
                        double tol = 1e-9) noexcept;
double polygon_min_distance(const Polygon2D& a, const Polygon2D& b,
                            double upper_bound_m = std::numeric_limits<double>::infinity(),
                            const AABB2D* aabb_a = nullptr, const AABB2D* aabb_b = nullptr) noexcept;

struct SafetyOccupancy {
  std::string agent_id;
  double timestamp = 0.0;
  double valid_until_timestamp = 0.0;
  std::vector<double> time_grid;
  BehaviorMode mode_id = BehaviorMode::LANE_KEEPING;
  double mode_probability = 0.0;
  std::vector<Polygon2D> occupancy_polygons;
  std::vector<AABB2D> polygon_aabbs;  // precomputed for O(1) broad-phase pruning
  bool validity = true;
};

struct OccupancyBuilderConfig {
  double confidence_level = 0.95;
  double min_mode_probability = 0.03;
  int max_modes_per_agent = 5;
  double localization_margin_m = 0.15;
  double model_margin_m = 0.10;
  double prediction_extra_margin_m = 0.05;
  int ellipse_vertices = 8;
  bool use_temporal_swept_hull = true;
};

class MultiModalOccupancyBuilder {
 public:
  explicit MultiModalOccupancyBuilder(OccupancyBuilderConfig cfg = OccupancyBuilderConfig{})
      : config_(cfg) {}

  std::vector<SafetyOccupancy> build(const AgentPrediction& pred,
                                     const AgentState& state,
                                     double now) const;

 private:
  SafetyOccupancy build_mode_tube(const AgentPrediction& pred,
                                  const ModePrediction& mode,
                                  double length, double width,
                                  double fallback_yaw) const;

  OccupancyBuilderConfig config_;
};

}  // namespace isa_mpc
