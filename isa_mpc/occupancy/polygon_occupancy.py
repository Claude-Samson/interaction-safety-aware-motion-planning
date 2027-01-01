"""2D convex polygon geometry, covariance-ellipse Minkowski inflation, SAT collision & distance.

All functions operate on 2D counter-clockwise convex polygons represented as
``np.ndarray`` of shape ``(V, 2)`` in meters. Pure NumPy implementation for
deterministic cross-platform behavior and easy C++17 porting in v1.0.
"""

from __future__ import annotations

import math

import numpy as np

from isa_mpc.uncertainty.calibration import chi2_2d_threshold


def convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain 2D convex hull returning CCW vertices ``(V, 2)``."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
        raise ValueError(f"convex_hull_2d requires shape (N>=3, 2), got {pts.shape}")

    # Lexicographical sort by (x, y)
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    sorted_pts = pts[order]

    # Deduplicate near-identical consecutive points
    unique: list[np.ndarray] = [sorted_pts[0]]
    for p in sorted_pts[1:]:
        if abs(p[0] - unique[-1][0]) > 1e-11 or abs(p[1] - unique[-1][1]) > 1e-11:
            unique.append(p)
    if len(unique) < 3:
        # Degenerate tiny patch -> expand microscopically into valid triangle
        c = unique[0]
        return np.array(
            [[c[0] - 1e-4, c[1] - 1e-4], [c[0] + 1e-4, c[1] - 1e-4], [c[0], c[1] + 1e-4]],
            dtype=np.float64,
        )

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[np.ndarray] = []
    for p in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 1e-12:
            lower.pop()
        lower.append(p)

    upper: list[np.ndarray] = []
    for p in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 1e-12:
            upper.pop()
        upper.append(p)

    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        c = np.mean(pts, axis=0)
        return np.array(
            [[c[0] - 1e-3, c[1] - 1e-3], [c[0] + 1e-3, c[1] - 1e-3], [c[0], c[1] + 1e-3]],
            dtype=np.float64,
        )
    return np.asarray(hull, dtype=np.float64)


def oriented_box_polygon(
    cx: float,
    cy: float,
    yaw: float,
    length: float,
    width: float,
) -> np.ndarray:
    """Return 4 CCW corners of an oriented rectangle centered at ``(cx, cy)``."""
    hl = 0.5 * float(length)
    hw = 0.5 * float(width)
    local = np.array(
        [[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]],
        dtype=np.float64,
    )
    c = math.cos(yaw)
    s = math.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return (local @ rot.T) + np.array([cx, cy], dtype=np.float64)


def ellipse_polygon_2d(
    cov_2d: np.ndarray,
    confidence: float = 0.95,
    extra_margin_m: float = 0.0,
    num_vertices: int = 8,
) -> np.ndarray:
    """Return a zero-centered CCW convex polygon outer-approximating a 2D Gaussian ellipse.

    Uses ``1 / cos(pi / num_vertices)`` circumscription scaling so the polygon
    conservatively encloses the exact smooth confidence ellipse (zero under-approximation).
    """
    cov = np.asarray(cov_2d, dtype=np.float64)
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-8)

    scale = math.sqrt(chi2_2d_threshold(confidence))
    circum_factor = 1.0 / math.cos(math.pi / max(num_vertices, 4))
    radii = (scale * np.sqrt(eigvals) + max(float(extra_margin_m), 0.0)) * circum_factor

    angles = np.linspace(0.0, 2.0 * math.pi, num_vertices, endpoint=False)
    unit_circle = np.stack([np.cos(angles) * radii[0], np.sin(angles) * radii[1]], axis=-1)
    pts = unit_circle @ eigvecs.T
    return convex_hull_2d(pts)


def inflate_vehicle_with_covariance(
    cx: float,
    cy: float,
    yaw: float,
    length: float,
    width: float,
    cov_2d: np.ndarray,
    confidence: float = 0.95,
    extra_margin_m: float = 0.0,
    ellipse_vertices: int = 8,
) -> np.ndarray:
    """Minkowski sum (convex hull of pairwise sums) of oriented vehicle box and covariance ellipse."""
    box = oriented_box_polygon(cx, cy, yaw, length, width)
    ell = ellipse_polygon_2d(
        cov_2d,
        confidence=confidence,
        extra_margin_m=extra_margin_m,
        num_vertices=ellipse_vertices,
    )
    # Pairwise Minkowski sum vertices: (4 * ellipse_vertices, 2)
    summed = (box[:, None, :] + ell[None, :, :]).reshape(-1, 2)
    return convex_hull_2d(summed)


def swept_convex_hull(poly_t: np.ndarray, poly_next: np.ndarray) -> np.ndarray:
    """Continuous swept convex hull covering movement from ``t`` to ``t+1``."""
    combined = np.vstack([np.asarray(poly_t, dtype=np.float64), np.asarray(poly_next, dtype=np.float64)])
    return convex_hull_2d(combined)


def polygon_area(poly: np.ndarray) -> float:
    """Shoelace area of a simple 2D polygon ``(V, 2)``."""
    p = np.asarray(poly, dtype=np.float64)
    x = p[:, 0]
    y = p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _edge_normals(poly: np.ndarray) -> np.ndarray:
    edges = np.roll(poly, -1, axis=0) - poly
    normals = np.stack([-edges[:, 1], edges[:, 0]], axis=-1)
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    valid = norms[:, 0] > 1e-12
    return normals[valid] / norms[valid]


def polygons_intersect(poly_a: np.ndarray, poly_b: np.ndarray, tol: float = 1e-9) -> bool:
    """Exact 2D convex polygon intersection test via Separating Axis Theorem (SAT)."""
    a = np.asarray(poly_a, dtype=np.float64)
    b = np.asarray(poly_b, dtype=np.float64)
    axes = np.vstack([_edge_normals(a), _edge_normals(b)])
    for axis in axes:
        proj_a = a @ axis
        proj_b = b @ axis
        if float(np.max(proj_a)) < float(np.min(proj_b)) - tol:
            return False
        if float(np.max(proj_b)) < float(np.min(proj_a)) - tol:
            return False
    return True


def _point_to_segment_distance(pt: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray) -> float:
    ab = seg_b - seg_a
    ab_sq = float(np.dot(ab, ab))
    if ab_sq <= 1e-15:
        return float(np.linalg.norm(pt - seg_a))
    t = float(np.clip(np.dot(pt - seg_a, ab) / ab_sq, 0.0, 1.0))
    proj = seg_a + t * ab
    return float(np.linalg.norm(pt - proj))


def polygon_min_distance(poly_a: np.ndarray, poly_b: np.ndarray) -> float:
    """Exact minimum Euclidean distance between two 2D convex polygons (0.0 if intersecting)."""
    a = np.asarray(poly_a, dtype=np.float64)
    b = np.asarray(poly_b, dtype=np.float64)
    if polygons_intersect(a, b):
        return 0.0

    best = math.inf
    na = a.shape[0]
    nb = b.shape[0]
    for i in range(na):
        p = a[i]
        for j in range(nb):
            d = _point_to_segment_distance(p, b[j], b[(j + 1) % nb])
            if d < best:
                best = d
    for j in range(nb):
        p = b[j]
        for i in range(na):
            d = _point_to_segment_distance(p, a[i], a[(i + 1) % na])
            if d < best:
                best = d
    return float(best)
