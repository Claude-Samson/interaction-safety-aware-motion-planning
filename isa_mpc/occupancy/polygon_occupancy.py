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

    # Convert to pure Python float tuples once (avoids slow per-scalar NumPy indexing in monotone chain)
    raw: list[tuple[float, float]] = [(float(x), float(y)) for x, y in pts.tolist()]
    raw.sort()

    # Deduplicate near-identical consecutive points
    unique: list[tuple[float, float]] = [raw[0]]
    ux, uy = raw[0]
    for px, py in raw[1:]:
        if abs(px - ux) > 1e-11 or abs(py - uy) > 1e-11:
            unique.append((px, py))
            ux, uy = px, py
    if len(unique) < 3:
        cx, cy = unique[0]
        return np.array(
            [[cx - 1e-4, cy - 1e-4], [cx + 1e-4, cy - 1e-4], [cx, cy + 1e-4]],
            dtype=np.float64,
        )

    lower: list[tuple[float, float]] = []
    for p in unique:
        px, py = p
        while len(lower) >= 2:
            ox, oy = lower[-2]
            ax, ay = lower[-1]
            if (ax - ox) * (py - oy) - (ay - oy) * (px - ox) <= 1e-12:
                lower.pop()
            else:
                break
        lower.append(p)

    upper: list[tuple[float, float]] = []
    for p in reversed(unique):
        px, py = p
        while len(upper) >= 2:
            ox, oy = upper[-2]
            ax, ay = upper[-1]
            if (ax - ox) * (py - oy) - (ay - oy) * (px - ox) <= 1e-12:
                upper.pop()
            else:
                break
        upper.append(p)

    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        cx = float(np.mean(pts[:, 0]))
        cy = float(np.mean(pts[:, 1]))
        return np.array(
            [[cx - 1e-3, cy - 1e-3], [cx + 1e-3, cy - 1e-3], [cx, cy + 1e-3]],
            dtype=np.float64,
        )
    return np.array(hull, dtype=np.float64)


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
    edges = np.empty_like(poly)
    edges[:-1] = poly[1:] - poly[:-1]
    edges[-1] = poly[0] - poly[-1]
    normals = np.empty_like(poly)
    normals[:, 0] = -edges[:, 1]
    normals[:, 1] = edges[:, 0]
    norms = np.hypot(normals[:, 0], normals[:, 1])
    valid = norms > 1e-12
    return normals[valid] / norms[valid, None]


def polygon_aabb(poly: np.ndarray) -> tuple[float, float, float, float]:
    """Return axis-aligned bounding box ``(min_x, min_y, max_x, max_y)``."""
    p = np.asarray(poly, dtype=np.float64)
    xs = p[:, 0]
    ys = p[:, 1]
    return (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))


def aabb_min_distance(
    aabb_a: tuple[float, float, float, float],
    aabb_b: tuple[float, float, float, float],
) -> float:
    """Exact Euclidean distance between two AABBs (guaranteed lower bound on exact polygon distance)."""
    dx = aabb_a[0] - aabb_b[2]
    if dx < 0.0:
        dx = aabb_b[0] - aabb_a[2]
        if dx < 0.0:
            dx = 0.0
    dy = aabb_a[1] - aabb_b[3]
    if dy < 0.0:
        dy = aabb_b[1] - aabb_a[3]
        if dy < 0.0:
            dy = 0.0
    if dx == 0.0:
        return dy
    if dy == 0.0:
        return dx
    return math.hypot(dx, dy)


def _points_to_segments_min_dist(pts: np.ndarray, poly: np.ndarray) -> float:
    """Vectorized minimum Euclidean distance from points ``(N, 2)`` to closed polygon edges ``(M, 2)``."""
    seg_a = poly  # (M, 2)
    ab = np.empty_like(poly)
    ab[:-1] = poly[1:] - poly[:-1]
    ab[-1] = poly[0] - poly[-1]
    ab_sq = ab[:, 0] * ab[:, 0] + ab[:, 1] * ab[:, 1]
    ab_sq_safe = np.where(ab_sq > 1e-15, ab_sq, 1.0)

    # Broadcast (N, 1, 2) - (1, M, 2) -> (N, M, 2)
    ap_x = pts[:, 0:1] - seg_a[None, :, 0]
    ap_y = pts[:, 1:2] - seg_a[None, :, 1]
    t = (ap_x * ab[None, :, 0] + ap_y * ab[None, :, 1]) / ab_sq_safe[None, :]
    np.clip(t, 0.0, 1.0, out=t)
    dx = ap_x - t * ab[None, :, 0]
    dy = ap_y - t * ab[None, :, 1]
    dist_sq = dx * dx + dy * dy
    return math.sqrt(max(float(dist_sq.min()), 0.0))


def polygons_intersect(
    poly_a: np.ndarray,
    poly_b: np.ndarray,
    tol: float = 1e-9,
    aabb_a: tuple[float, float, float, float] | None = None,
    aabb_b: tuple[float, float, float, float] | None = None,
) -> bool:
    """Exact 2D convex polygon intersection test via broad-phase AABB + vectorized SAT."""
    a = np.asarray(poly_a, dtype=np.float64)
    b = np.asarray(poly_b, dtype=np.float64)
    aa = polygon_aabb(a) if aabb_a is None else aabb_a
    ab = polygon_aabb(b) if aabb_b is None else aabb_b
    # Broad-phase AABB rejection (100% exact)
    if aa[2] < ab[0] - tol or ab[2] < aa[0] - tol or aa[3] < ab[1] - tol or ab[3] < aa[1] - tol:
        return False
    axes = np.vstack([_edge_normals(a), _edge_normals(b)])
    proj_a = a @ axes.T
    proj_b = b @ axes.T
    if np.any(proj_a.max(axis=0) < proj_b.min(axis=0) - tol):
        return False
    if np.any(proj_b.max(axis=0) < proj_a.min(axis=0) - tol):
        return False
    return True


def polygon_min_distance(
    poly_a: np.ndarray,
    poly_b: np.ndarray,
    upper_bound_m: float = math.inf,
    aabb_a: tuple[float, float, float, float] | None = None,
    aabb_b: tuple[float, float, float, float] | None = None,
) -> float:
    """Exact minimum Euclidean distance between two 2D convex polygons (0.0 if intersecting).

    If ``upper_bound_m`` is finite and the broad-phase AABB lower bound already exceeds
    ``upper_bound_m``, returns the AABB lower bound immediately (provably ``<= exact``
    and ``> upper_bound_m``, never missing any collision or closer distance).
    """
    a = np.asarray(poly_a, dtype=np.float64)
    b = np.asarray(poly_b, dtype=np.float64)
    aa = polygon_aabb(a) if aabb_a is None else aabb_a
    ab = polygon_aabb(b) if aabb_b is None else aabb_b
    d_aabb = aabb_min_distance(aa, ab)
    if math.isfinite(upper_bound_m) and d_aabb > upper_bound_m:
        return d_aabb
    if d_aabb == 0.0 and polygons_intersect(a, b, aabb_a=aa, aabb_b=ab):
        return 0.0
    d1 = _points_to_segments_min_dist(a, b)
    d2 = _points_to_segments_min_dist(b, a)
    return float(min(d1, d2))
