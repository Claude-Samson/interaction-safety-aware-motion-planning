#include "isa_mpc/occupancy/polygon_occupancy.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace isa_mpc {
namespace {

inline double cross2d(const Vec2& o, const Vec2& a, const Vec2& b) noexcept {
  return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

inline double point_to_segment_dist_sq(const Vec2& p, const Vec2& a, const Vec2& b) noexcept {
  const double abx = b.x - a.x;
  const double aby = b.y - a.y;
  const double ab_sq = abx * abx + aby * aby;
  double t = 0.0;
  if (ab_sq > 1e-15) {
    t = ((p.x - a.x) * abx + (p.y - a.y) * aby) / ab_sq;
    t = std::clamp(t, 0.0, 1.0);
  }
  const double dx = p.x - (a.x + t * abx);
  const double dy = p.y - (a.y + t * aby);
  return dx * dx + dy * dy;
}

double points_to_poly_edges_min_dist_sq(const Polygon2D& pts, const Polygon2D& poly) noexcept {
  double best = std::numeric_limits<double>::infinity();
  const std::size_t m = poly.size();
  for (const auto& p : pts) {
    for (std::size_t j = 0; j < m; ++j) {
      const Vec2& a = poly[j];
      const Vec2& b = poly[(j + 1 == m) ? 0 : (j + 1)];
      const double d2 = point_to_segment_dist_sq(p, a, b);
      if (d2 < best) best = d2;
    }
  }
  return best;
}

bool separated_along_normals(const Polygon2D& src, const Polygon2D& a, const Polygon2D& b,
                             double tol) noexcept {
  const std::size_t n = src.size();
  for (std::size_t i = 0; i < n; ++i) {
    const Vec2& p0 = src[i];
    const Vec2& p1 = src[(i + 1 == n) ? 0 : (i + 1)];
    const double ex = p1.x - p0.x;
    const double ey = p1.y - p0.y;
    const double len = std::hypot(ex, ey);
    if (len <= 1e-12) continue;
    const double nx = -ey / len;
    const double ny = ex / len;

    double a_min = std::numeric_limits<double>::infinity();
    double a_max = -std::numeric_limits<double>::infinity();
    for (const auto& v : a) {
      const double proj = v.x * nx + v.y * ny;
      if (proj < a_min) a_min = proj;
      if (proj > a_max) a_max = proj;
    }
    double b_min = std::numeric_limits<double>::infinity();
    double b_max = -std::numeric_limits<double>::infinity();
    for (const auto& v : b) {
      const double proj = v.x * nx + v.y * ny;
      if (proj < b_min) b_min = proj;
      if (proj > b_max) b_max = proj;
    }
    if (a_max < b_min - tol || b_max < a_min - tol) return true;
  }
  return false;
}

}  // namespace

Polygon2D convex_hull_2d(std::vector<Vec2> pts) {
  if (pts.size() < 3) {
    throw std::invalid_argument("convex_hull_2d requires at least 3 points");
  }
  std::sort(pts.begin(), pts.end(), [](const Vec2& a, const Vec2& b) {
    return (a.x < b.x) || (a.x == b.x && a.y < b.y);
  });

  std::vector<Vec2> uniq;
  uniq.reserve(pts.size());
  uniq.push_back(pts[0]);
  for (std::size_t i = 1; i < pts.size(); ++i) {
    if (std::abs(pts[i].x - uniq.back().x) > 1e-11 ||
        std::abs(pts[i].y - uniq.back().y) > 1e-11) {
      uniq.push_back(pts[i]);
    }
  }
  if (uniq.size() < 3) {
    const Vec2 c = uniq[0];
    return {{c.x - 1e-4, c.y - 1e-4}, {c.x + 1e-4, c.y - 1e-4}, {c.x, c.y + 1e-4}};
  }

  std::vector<Vec2> lower;
  lower.reserve(uniq.size());
  for (const auto& p : uniq) {
    while (lower.size() >= 2 && cross2d(lower[lower.size() - 2], lower.back(), p) <= 1e-12) {
      lower.pop_back();
    }
    lower.push_back(p);
  }

  std::vector<Vec2> upper;
  upper.reserve(uniq.size());
  for (auto it = uniq.rbegin(); it != uniq.rend(); ++it) {
    while (upper.size() >= 2 && cross2d(upper[upper.size() - 2], upper.back(), *it) <= 1e-12) {
      upper.pop_back();
    }
    upper.push_back(*it);
  }

  lower.pop_back();
  upper.pop_back();
  lower.insert(lower.end(), upper.begin(), upper.end());
  if (lower.size() < 3) {
    double cx = 0.0, cy = 0.0;
    for (const auto& p : pts) {
      cx += p.x;
      cy += p.y;
    }
    cx /= static_cast<double>(pts.size());
    cy /= static_cast<double>(pts.size());
    return {{cx - 1e-3, cy - 1e-3}, {cx + 1e-3, cy - 1e-3}, {cx, cy + 1e-3}};
  }
  return lower;
}

Polygon2D oriented_box_polygon(double cx, double cy, double yaw, double length, double width) {
  const double hl = 0.5 * length;
  const double hw = 0.5 * width;
  const double c = std::cos(yaw);
  const double s = std::sin(yaw);
  const Vec2 local[4] = {{-hl, -hw}, {hl, -hw}, {hl, hw}, {-hl, hw}};
  Polygon2D out(4);
  for (int i = 0; i < 4; ++i) {
    out[i] = {cx + local[i].x * c - local[i].y * s, cy + local[i].x * s + local[i].y * c};
  }
  return out;
}

Polygon2D ellipse_polygon_2d(const Mat2& cov_2d, double confidence, double extra_margin_m,
                             int num_vertices) {
  double eigvals[2];
  Mat2 eigvecs;
  eigh_2x2(cov_2d, eigvals, eigvecs);
  eigvals[0] = std::max(eigvals[0], 1e-8);
  eigvals[1] = std::max(eigvals[1], 1e-8);

  const double scale = std::sqrt(chi2_2d_threshold(confidence));
  const int nv = std::max(num_vertices, 4);
  const double circum = 1.0 / std::cos(kPi / static_cast<double>(nv));
  const double extra = std::max(extra_margin_m, 0.0);
  const double r0 = (scale * std::sqrt(eigvals[0]) + extra) * circum;
  const double r1 = (scale * std::sqrt(eigvals[1]) + extra) * circum;

  std::vector<Vec2> pts(static_cast<std::size_t>(nv));
  for (int i = 0; i < nv; ++i) {
    const double ang = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(nv);
    const double ux = std::cos(ang) * r0;
    const double uy = std::sin(ang) * r1;
    // pts = unit_circle @ eigvecs.T
    pts[static_cast<std::size_t>(i)] = {
        ux * eigvecs(0, 0) + uy * eigvecs(0, 1),
        ux * eigvecs(1, 0) + uy * eigvecs(1, 1),
    };
  }
  return convex_hull_2d(std::move(pts));
}

Polygon2D inflate_vehicle_with_covariance(double cx, double cy, double yaw,
                                          double length, double width,
                                          const Mat2& cov_2d, double confidence,
                                          double extra_margin_m, int ellipse_vertices) {
  const Polygon2D box = oriented_box_polygon(cx, cy, yaw, length, width);
  const Polygon2D ell = ellipse_polygon_2d(cov_2d, confidence, extra_margin_m, ellipse_vertices);
  std::vector<Vec2> summed;
  summed.reserve(box.size() * ell.size());
  for (const auto& b : box) {
    for (const auto& e : ell) {
      summed.push_back({b.x + e.x, b.y + e.y});
    }
  }
  return convex_hull_2d(std::move(summed));
}

Polygon2D swept_convex_hull(const Polygon2D& poly_t, const Polygon2D& poly_next) {
  std::vector<Vec2> comb;
  comb.reserve(poly_t.size() + poly_next.size());
  comb.insert(comb.end(), poly_t.begin(), poly_t.end());
  comb.insert(comb.end(), poly_next.begin(), poly_next.end());
  return convex_hull_2d(std::move(comb));
}

AABB2D polygon_aabb(const Polygon2D& poly) noexcept {
  AABB2D box{poly[0].x, poly[0].y, poly[0].x, poly[0].y};
  for (std::size_t i = 1; i < poly.size(); ++i) {
    if (poly[i].x < box.min_x) box.min_x = poly[i].x;
    if (poly[i].x > box.max_x) box.max_x = poly[i].x;
    if (poly[i].y < box.min_y) box.min_y = poly[i].y;
    if (poly[i].y > box.max_y) box.max_y = poly[i].y;
  }
  return box;
}

double aabb_min_distance(const AABB2D& a, const AABB2D& b) noexcept {
  double dx = a.min_x - b.max_x;
  if (dx < 0.0) {
    dx = b.min_x - a.max_x;
    if (dx < 0.0) dx = 0.0;
  }
  double dy = a.min_y - b.max_y;
  if (dy < 0.0) {
    dy = b.min_y - a.max_y;
    if (dy < 0.0) dy = 0.0;
  }
  if (dx == 0.0) return dy;
  if (dy == 0.0) return dx;
  return std::hypot(dx, dy);
}

bool polygons_intersect(const Polygon2D& a, const Polygon2D& b,
                        const AABB2D* aabb_a, const AABB2D* aabb_b, double tol) noexcept {
  const AABB2D aa = aabb_a ? *aabb_a : polygon_aabb(a);
  const AABB2D ab = aabb_b ? *aabb_b : polygon_aabb(b);
  if (aa.max_x < ab.min_x - tol || ab.max_x < aa.min_x - tol ||
      aa.max_y < ab.min_y - tol || ab.max_y < aa.min_y - tol) {
    return false;
  }
  if (separated_along_normals(a, a, b, tol)) return false;
  if (separated_along_normals(b, a, b, tol)) return false;
  return true;
}

double polygon_min_distance(const Polygon2D& a, const Polygon2D& b,
                            double upper_bound_m,
                            const AABB2D* aabb_a, const AABB2D* aabb_b) noexcept {
  const AABB2D aa = aabb_a ? *aabb_a : polygon_aabb(a);
  const AABB2D ab = aabb_b ? *aabb_b : polygon_aabb(b);
  const double d_lb = aabb_min_distance(aa, ab);
  if (std::isfinite(upper_bound_m) && d_lb > upper_bound_m) return d_lb;
  if (d_lb == 0.0 && polygons_intersect(a, b, &aa, &ab)) return 0.0;
  const double d2_1 = points_to_poly_edges_min_dist_sq(a, b);
  const double d2_2 = points_to_poly_edges_min_dist_sq(b, a);
  return std::sqrt(std::max(std::min(d2_1, d2_2), 0.0));
}

SafetyOccupancy MultiModalOccupancyBuilder::build_mode_tube(
    const AgentPrediction& pred, const ModePrediction& mode,
    double length, double width, double fallback_yaw) const {
  const std::size_t t_len = mode.trajectory.size();
  std::vector<double> yaws(t_len);
  for (std::size_t idx = 0; idx < t_len; ++idx) {
    const double vx = mode.trajectory[idx][1];
    const double vy = mode.trajectory[idx][4];
    if (std::hypot(vx, vy) > 0.25) {
      yaws[idx] = std::atan2(vy, vx);
    } else if (idx > 0) {
      yaws[idx] = yaws[idx - 1];
    } else {
      yaws[idx] = fallback_yaw;
    }
  }

  const double base_margin = config_.localization_margin_m + config_.model_margin_m +
                             config_.prediction_extra_margin_m;
  std::vector<Polygon2D> instant(t_len);
  for (std::size_t idx = 0; idx < t_len; ++idx) {
    instant[idx] = inflate_vehicle_with_covariance(
        mode.trajectory[idx][0], mode.trajectory[idx][3], yaws[idx],
        length, width, mode.pos_2d_cov(idx),
        config_.confidence_level, base_margin, config_.ellipse_vertices);
  }

  SafetyOccupancy occ;
  occ.agent_id = pred.agent_id;
  occ.timestamp = pred.prediction_timestamp;
  occ.valid_until_timestamp = pred.valid_until_timestamp;
  occ.time_grid = pred.time_grid;
  occ.mode_id = mode.mode_id;
  occ.mode_probability = mode.probability;
  occ.validity = true;
  occ.occupancy_polygons.resize(t_len);
  occ.polygon_aabbs.resize(t_len);

  for (std::size_t idx = 0; idx < t_len; ++idx) {
    if (config_.use_temporal_swept_hull && idx + 1 < t_len) {
      occ.occupancy_polygons[idx] = swept_convex_hull(instant[idx], instant[idx + 1]);
    } else {
      occ.occupancy_polygons[idx] = std::move(instant[idx]);
    }
    occ.polygon_aabbs[idx] = polygon_aabb(occ.occupancy_polygons[idx]);
  }
  return occ;
}

std::vector<SafetyOccupancy> MultiModalOccupancyBuilder::build(
    const AgentPrediction& pred, const AgentState& state, double now) const {
  if (pred.status == PredictionStatus::INVALID) {
    throw std::runtime_error("Refusing to build occupancy from INVALID prediction");
  }
  if (pred.is_expired(now)) {
    throw std::runtime_error("Refusing to consume expired prediction");
  }

  auto select_modes = [&](const std::vector<ModePrediction>& modes) {
    std::vector<const ModePrediction*> valid;
    for (const auto& m : modes) {
      if (m.validity && m.probability >= config_.min_mode_probability) valid.push_back(&m);
    }
    if (valid.empty() && !modes.empty()) {
      const ModePrediction* best = &modes[0];
      for (const auto& m : modes) {
        if (m.probability > best->probability) best = &m;
      }
      valid.push_back(best);
    }
    std::sort(valid.begin(), valid.end(), [](const ModePrediction* a, const ModePrediction* b) {
      return a->probability > b->probability;
    });
    if (static_cast<int>(valid.size()) > config_.max_modes_per_agent) {
      valid.resize(static_cast<std::size_t>(config_.max_modes_per_agent));
    }
    return valid;
  };

  std::vector<SafetyOccupancy> tubes;
  for (const auto* m : select_modes(pred.modes)) {
    tubes.push_back(build_mode_tube(pred, *m, state.length, state.width, state.yaw));
  }
  for (const auto* m : select_modes(pred.auxiliary_imm_modes)) {
    tubes.push_back(build_mode_tube(pred, *m, state.length, state.width, state.yaw));
  }
  return tubes;
}

}  // namespace isa_mpc
