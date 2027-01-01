#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace isa_mpc {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kGravity = 9.80665;

struct Vec2 {
  double x = 0.0;
  double y = 0.0;
};

using Vec3 = std::array<double, 3>;
using Vec6 = std::array<double, 6>;

template <std::size_t R, std::size_t C>
struct Mat {
  std::array<double, R * C> data{};

  double& operator()(std::size_t r, std::size_t c) noexcept { return data[r * C + c]; }
  double operator()(std::size_t r, std::size_t c) const noexcept { return data[r * C + c]; }

  static Mat<R, C> Zero() noexcept {
    Mat<R, C> m;
    m.data.fill(0.0);
    return m;
  }

  static Mat<R, C> Identity() noexcept {
    static_assert(R == C, "Identity requires square matrix");
    Mat<R, C> m = Zero();
    for (std::size_t i = 0; i < R; ++i) m(i, i) = 1.0;
    return m;
  }
};

using Mat2 = Mat<2, 2>;
using Mat3 = Mat<3, 3>;
using Mat6 = Mat<6, 6>;
using Mat3x6 = Mat<3, 6>;
using Mat6x3 = Mat<6, 3>;

inline double wrap_angle(double a) noexcept {
  double r = std::fmod(a + kPi, 2.0 * kPi);
  if (r < 0.0) r += 2.0 * kPi;
  return r - kPi;
}

template <std::size_t R, std::size_t K, std::size_t C>
inline Mat<R, C> matmul(const Mat<R, K>& a, const Mat<K, C>& b) noexcept {
  Mat<R, C> out = Mat<R, C>::Zero();
  for (std::size_t i = 0; i < R; ++i) {
    for (std::size_t k = 0; k < K; ++k) {
      const double aik = a(i, k);
      if (aik == 0.0) continue;
      for (std::size_t j = 0; j < C; ++j) {
        out(i, j) += aik * b(k, j);
      }
    }
  }
  return out;
}

template <std::size_t R, std::size_t C>
inline Mat<C, R> transpose(const Mat<R, C>& a) noexcept {
  Mat<C, R> out;
  for (std::size_t i = 0; i < R; ++i) {
    for (std::size_t j = 0; j < C; ++j) {
      out(j, i) = a(i, j);
    }
  }
  return out;
}

template <std::size_t R, std::size_t C>
inline std::array<double, R> matvec(const Mat<R, C>& a, const std::array<double, C>& v) noexcept {
  std::array<double, R> out{};
  for (std::size_t i = 0; i < R; ++i) {
    double s = 0.0;
    for (std::size_t j = 0; j < C; ++j) s += a(i, j) * v[j];
    out[i] = s;
  }
  return out;
}

template <std::size_t R, std::size_t C>
inline Mat<R, C> matadd(const Mat<R, C>& a, const Mat<R, C>& b) noexcept {
  Mat<R, C> out;
  for (std::size_t i = 0; i < R * C; ++i) out.data[i] = a.data[i] + b.data[i];
  return out;
}

template <std::size_t R, std::size_t C>
inline Mat<R, C> matsub(const Mat<R, C>& a, const Mat<R, C>& b) noexcept {
  Mat<R, C> out;
  for (std::size_t i = 0; i < R * C; ++i) out.data[i] = a.data[i] - b.data[i];
  return out;
}

// Fast exact symmetric 3x3 Cholesky: L * L^T = A (lower triangular).
inline bool cholesky3(const Mat3& a, Mat3& l) noexcept {
  l = Mat3::Zero();
  const double d00 = a(0, 0);
  if (d00 <= 0.0) return false;
  l(0, 0) = std::sqrt(d00);
  l(1, 0) = a(1, 0) / l(0, 0);
  l(2, 0) = a(2, 0) / l(0, 0);

  const double d11 = a(1, 1) - l(1, 0) * l(1, 0);
  if (d11 <= 0.0) return false;
  l(1, 1) = std::sqrt(d11);
  l(2, 1) = (a(2, 1) - l(2, 0) * l(1, 0)) / l(1, 1);

  const double d22 = a(2, 2) - l(2, 0) * l(2, 0) - l(2, 1) * l(2, 1);
  if (d22 <= 0.0) return false;
  l(2, 2) = std::sqrt(d22);
  return true;
}

// Solve L * y = b for lower triangular 3x3 L.
inline Vec3 forward_solve3(const Mat3& l, const Vec3& b) noexcept {
  Vec3 y{};
  y[0] = b[0] / l(0, 0);
  y[1] = (b[1] - l(1, 0) * y[0]) / l(1, 1);
  y[2] = (b[2] - l(2, 0) * y[0] - l(2, 1) * y[1]) / l(2, 2);
  return y;
}

// Solve L^T * x = y for lower triangular 3x3 L.
inline Vec3 backward_solve3(const Mat3& l, const Vec3& y) noexcept {
  Vec3 x{};
  x[2] = y[2] / l(2, 2);
  x[1] = (y[1] - l(2, 1) * x[2]) / l(1, 1);
  x[0] = (y[0] - l(1, 0) * x[1] - l(2, 0) * x[2]) / l(0, 0);
  return x;
}

// Exact symmetric 2x2 eigendecomposition: eigvals[0] <= eigvals[1], columns of eigvecs are unit eigenvectors.
inline void eigh_2x2(const Mat2& cov_in, double eigvals[2], Mat2& eigvecs) noexcept {
  const double a = cov_in(0, 0);
  const double b = 0.5 * (cov_in(0, 1) + cov_in(1, 0));
  const double d = cov_in(1, 1);

  const double tr = a + d;
  const double diff = a - d;
  const double disc = std::hypot(diff, 2.0 * b);
  eigvals[0] = 0.5 * (tr - disc);
  eigvals[1] = 0.5 * (tr + disc);

  if (std::abs(b) < 1e-15) {
    if (a <= d) {
      eigvecs(0, 0) = 1.0; eigvecs(1, 0) = 0.0;
      eigvecs(0, 1) = 0.0; eigvecs(1, 1) = 1.0;
    } else {
      eigvecs(0, 0) = 0.0; eigvecs(1, 0) = 1.0;
      eigvecs(0, 1) = 1.0; eigvecs(1, 1) = 0.0;
    }
    return;
  }

  // Eigenvector for lambda_1 (larger)
  const double v1x = eigvals[1] - d;
  const double v1y = b;
  const double n1 = std::hypot(v1x, v1y);
  const double ux = v1x / n1;
  const double uy = v1y / n1;
  // Orthogonal eigenvector for lambda_0 (smaller)
  eigvecs(0, 0) = -uy;
  eigvecs(1, 0) = ux;
  eigvecs(0, 1) = ux;
  eigvecs(1, 1) = uy;
}

// Symmetrize N x N matrix and ensure all eigenvalues >= eps via fast Cholesky check + Jacobi fallback.
template <std::size_t N>
inline Mat<N, N> symmetrize_spd(const Mat<N, N>& mat, double eps) noexcept {
  Mat<N, N> sym;
  for (std::size_t i = 0; i < N; ++i) {
    sym(i, i) = mat(i, i);
    for (std::size_t j = i + 1; j < N; ++j) {
      const double v = 0.5 * (mat(i, j) + mat(j, i));
      sym(i, j) = v;
      sym(j, i) = v;
    }
  }
  // Fast check: try Cholesky of (sym - eps * I). If it succeeds, min_eig >= eps already!
  Mat<N, N> l = Mat<N, N>::Zero();
  bool ok = true;
  for (std::size_t i = 0; i < N && ok; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      double s = sym(i, j) - (i == j ? eps : 0.0);
      for (std::size_t k = 0; k < j; ++k) s -= l(i, k) * l(j, k);
      if (i == j) {
        if (s <= 0.0) {
          ok = false;
          break;
        }
        l(i, j) = std::sqrt(s);
      } else {
        l(i, j) = s / l(j, j);
      }
    }
  }
  if (ok) return sym;

  // Fallback: cyclic Jacobi to compute exact minimum eigenvalue of symmetric N x N matrix.
  Mat<N, N> a = sym;
  for (int iter = 0; iter < 40; ++iter) {
    double max_off = 0.0;
    std::size_t p = 0, q = 1;
    for (std::size_t i = 0; i < N; ++i) {
      for (std::size_t j = i + 1; j < N; ++j) {
        const double av = std::abs(a(i, j));
        if (av > max_off) {
          max_off = av;
          p = i;
          q = j;
        }
      }
    }
    if (max_off < 1e-13) break;
    const double app = a(p, p), aqq = a(q, q), apq = a(p, q);
    const double tau = (aqq - app) / (2.0 * apq);
    const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                  : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
    const double c = 1.0 / std::sqrt(1.0 + t * t);
    const double s = t * c;

    a(p, p) = app - t * apq;
    a(q, q) = aqq + t * apq;
    a(p, q) = 0.0;
    a(q, p) = 0.0;
    for (std::size_t r = 0; r < N; ++r) {
      if (r == p || r == q) continue;
      const double arp = a(r, p), arq = a(r, q);
      a(r, p) = c * arp - s * arq;
      a(p, r) = a(r, p);
      a(r, q) = s * arp + c * arq;
      a(q, r) = a(r, q);
    }
  }
  double min_eig = a(0, 0);
  for (std::size_t i = 1; i < N; ++i) min_eig = std::min(min_eig, a(i, i));
  if (min_eig < eps) {
    const double lift = eps - min_eig;
    for (std::size_t i = 0; i < N; ++i) sym(i, i) += lift;
  }
  return sym;
}

inline double chi2_2d_threshold(double confidence) {
  if (!(confidence > 0.0 && confidence < 1.0)) {
    throw std::invalid_argument("confidence must be in (0, 1)");
  }
  return -2.0 * std::log(1.0 - confidence);
}

}  // namespace isa_mpc
