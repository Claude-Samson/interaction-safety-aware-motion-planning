"""Zero-dependency nuPlan GeoPackage (`.gpkg`) vector-map lane centerline prior extractor.

Parses OGC GeoPackage WKB ``LineString`` geometries directly from nuPlan's
``baseline_paths`` (and speed limits from ``lanes_polygons`` / ``lane_connectors``)
via ``sqlite3 + struct + numpy``, projects WGS84 (EPSG:4326) to exact UTM
(EPSG:326xx / 327xx) via analytic Transverse Mercator formulas (< 1 mm accuracy),
and extracts per-agent road-tangent lane priors:
- Matched vector lane tangent heading (critical for perpendicular/opposing traffic at intersections);
- Real left/current/right adjacent lane lateral offsets;
- Topology flags (``has_left_lane``, ``has_right_lane``, ``is_lane_connector``);
- Road speed limit prior.
"""

from __future__ import annotations

from dataclasses import dataclass
import glob
import math
from pathlib import Path
import sqlite3
import struct
from typing import Optional

import numpy as np

from isa_mpc.ego.geometry import wrap_angle

DEFAULT_NUPLAN_MAPS_DIR = "/data/datasets/nuplan/maps"


def wgs84_to_utm(lon_deg: np.ndarray, lat_deg: np.ndarray, epsg: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytic WGS84 (EPSG:4326) -> UTM (EPSG:326xx / 327xx) projection (< 1 mm accuracy)."""
    if 32601 <= epsg <= 32660:
        zone = epsg - 32600
        northern = True
    elif 32701 <= epsg <= 32760:
        zone = epsg - 32700
        northern = False
    else:
        raise ValueError(f"Unsupported UTM EPSG code: {epsg}")

    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996

    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    lon0 = math.radians((zone - 1) * 6.0 - 180.0 + 3.0)

    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    tan_lat = np.tan(lat)

    n_val = a / np.sqrt(1.0 - e2 * sin_lat * sin_lat)
    t_val = tan_lat * tan_lat
    c_val = ep2 * cos_lat * cos_lat
    a_val = cos_lat * (lon - lon0)

    e4 = e2 * e2
    e6 = e4 * e2
    m_val = a * (
        (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * lat
        - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * np.sin(2.0 * lat)
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * np.sin(4.0 * lat)
        - (35.0 * e6 / 3072.0) * np.sin(6.0 * lat)
    )

    a2 = a_val * a_val
    a3 = a2 * a_val
    a4 = a2 * a2
    a5 = a4 * a_val
    a6 = a4 * a2

    easting = 500000.0 + k0 * n_val * (
        a_val
        + (1.0 - t_val + c_val) * a3 / 6.0
        + (5.0 - 18.0 * t_val + t_val * t_val + 72.0 * c_val - 58.0 * ep2) * a5 / 120.0
    )
    northing = k0 * (
        m_val
        + n_val
        * tan_lat
        * (
            a2 / 2.0
            + (5.0 - t_val + 9.0 * c_val + 4.0 * c_val * c_val) * a4 / 24.0
            + (61.0 - 58.0 * t_val + t_val * t_val + 600.0 * c_val - 330.0 * ep2) * a6 / 720.0
        )
    )
    if not northern:
        northing = northing + 10000000.0
    return easting, northing


def parse_gpkg_linestring(blob: bytes) -> tuple[int, np.ndarray]:
    """Parse an OGC GeoPackage Binary Geometry LineString into ``(srs_id, coords (N, 2))``."""
    if len(blob) < 16 or blob[0:2] != b"GP":
        raise ValueError("Not a valid GeoPackage binary geometry header")
    flags = blob[3]
    header_le = bool(flags & 0x01)
    env_ind = (flags >> 1) & 0x07
    env_sizes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
    if env_ind not in env_sizes:
        raise ValueError(f"Unsupported GPKG envelope indicator: {env_ind}")

    hdr_endian = "<" if header_le else ">"
    srs_id = int(struct.unpack(f"{hdr_endian}i", blob[4:8])[0])
    wkb_off = 8 + env_sizes[env_ind]

    wkb_le = blob[wkb_off] == 1
    e = "<" if wkb_le else ">"
    wkb_type = int(struct.unpack(f"{e}I", blob[wkb_off + 1 : wkb_off + 5])[0])
    base_type = wkb_type & 0xFF
    if base_type != 2:  # LineString
        raise ValueError(f"Expected WKB LineString (2), got {wkb_type}")

    has_z = bool((wkb_type & 0x80000000) or (1000 <= wkb_type < 2000) or (3000 <= wkb_type < 4000))
    has_m = bool((wkb_type & 0x40000000) or (2000 <= wkb_type < 3000) or (3000 <= wkb_type < 4000))
    stride_doubles = 2 + int(has_z) + int(has_m)

    n_pts = int(struct.unpack(f"{e}I", blob[wkb_off + 5 : wkb_off + 9])[0])
    data_start = wkb_off + 9
    raw = np.frombuffer(
        blob,
        dtype=np.dtype(f"{e}f8"),
        count=n_pts * stride_doubles,
        offset=data_start,
    ).reshape(n_pts, stride_doubles)
    return srs_id, raw[:, :2].astype(np.float64, copy=True)


@dataclass(frozen=True)
class VectorLaneBaseline:
    fid: int
    points_utm: np.ndarray        # shape (N, 2) in UTM meters
    headings_rad: np.ndarray      # shape (N,) unit tangent angles
    aabb_utm: tuple[float, float, float, float]
    is_connector: bool
    speed_limit_mps: Optional[float]


@dataclass(frozen=True)
class AgentMapLanePrior:
    """Matched real vector-map lane prior for one surrounding vehicle in the scene local frame."""

    matched: bool
    lane_heading_local_rad: float           # matched lane tangent angle in scene local frame
    center_offset_in_lane_frame_m: float    # lateral offset of matched lane center (= 0.0 when centered)
    lane_centers_in_lane_frame: tuple[float, ...]
    lane_bounds_in_lane_frame: tuple[float, ...]
    current_lane_idx: int
    has_left_lane: bool
    has_right_lane: bool
    is_lane_connector: bool
    speed_limit_mps: Optional[float]
    lateral_dist_to_centerline_m: float


class NuPlanVectorMap:
    """In-memory spatial cache of nuPlan vector lane baselines from a ``map.gpkg`` file."""

    def __init__(self, gpkg_path: str | Path, target_epsg: int = 32611) -> None:
        self.gpkg_path = Path(gpkg_path)
        self.target_epsg = int(target_epsg)
        self.baselines: list[VectorLaneBaseline] = []
        self._load()

    def _load(self) -> None:
        if not self.gpkg_path.exists():
            raise FileNotFoundError(f"nuPlan map.gpkg not found: {self.gpkg_path}")

        conn = sqlite3.connect(f"file:{self.gpkg_path}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            # Map lane_fid & lane_connector_fid -> speed_limit_mps
            lane_speed: dict[int, Optional[float]] = {}
            conn_speed: dict[int, Optional[float]] = {}
            tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "lanes_polygons" in tables:
                for fid, spd in cur.execute("SELECT lane_fid, speed_limit_mps FROM lanes_polygons").fetchall():
                    if fid is not None:
                        lane_speed[int(fid)] = float(spd) if spd is not None and float(spd) > 0.5 else None
            if "lane_connectors" in tables:
                for fid, spd in cur.execute("SELECT fid, speed_limit_mps FROM lane_connectors").fetchall():
                    if fid is not None:
                        conn_speed[int(fid)] = float(spd) if spd is not None and float(spd) > 0.5 else None

            rows = cur.execute(
                "SELECT fid, lane_fid, lane_connector_fid, geom FROM baseline_paths WHERE geom IS NOT NULL"
            ).fetchall()
            for fid, lane_fid, conn_fid, blob in rows:
                try:
                    srs_id, pts = parse_gpkg_linestring(blob)
                except ValueError:
                    continue
                if pts.shape[0] < 2:
                    continue
                if srs_id == 4326:
                    ux, uy = wgs84_to_utm(pts[:, 0], pts[:, 1], self.target_epsg)
                    pts_utm = np.stack([ux, uy], axis=-1)
                else:
                    pts_utm = pts

                diffs = np.diff(pts_utm, axis=0)
                seg_h = np.arctan2(diffs[:, 1], diffs[:, 0])
                headings = np.concatenate([seg_h, seg_h[-1:]])
                aabb = (
                    float(pts_utm[:, 0].min()),
                    float(pts_utm[:, 1].min()),
                    float(pts_utm[:, 0].max()),
                    float(pts_utm[:, 1].max()),
                )
                is_conn = conn_fid is not None
                spd = (
                    conn_speed.get(int(conn_fid))
                    if is_conn
                    else (lane_speed.get(int(lane_fid)) if lane_fid is not None else None)
                )
                self.baselines.append(
                    VectorLaneBaseline(
                        fid=int(fid),
                        points_utm=pts_utm,
                        headings_rad=headings,
                        aabb_utm=aabb,
                        is_connector=is_conn,
                        speed_limit_mps=spd,
                    )
                )
        finally:
            conn.close()

    def query_agent_lane_prior(
        self,
        agent_x_local: float,
        agent_y_local: float,
        agent_yaw_local: float,
        anchor_x_utm: float,
        anchor_y_utm: float,
        anchor_psi: float,
        search_radius_m: float = 12.0,
        max_heading_diff_rad: float = math.radians(50.0),
    ) -> AgentMapLanePrior:
        """Match an agent to its true vector lane centerline & adjacent lanes in scene local frame."""
        c0 = math.cos(anchor_psi)
        s0 = math.sin(anchor_psi)
        ax_utm = anchor_x_utm + agent_x_local * c0 - agent_y_local * s0
        ay_utm = anchor_y_utm + agent_x_local * s0 + agent_y_local * c0
        ayaw_utm = wrap_angle(agent_yaw_local + anchor_psi)

        # Collect nearby heading-compatible lane centerlines
        matches: list[tuple[float, float, float, VectorLaneBaseline]] = []  # (dist, signed_lat, heading_utm, bl)
        for bl in self.baselines:
            bx0, by0, bx1, by1 = bl.aabb_utm
            if (
                ax_utm < bx0 - search_radius_m
                or ax_utm > bx1 + search_radius_m
                or ay_utm < by0 - search_radius_m
                or ay_utm > by1 + search_radius_m
            ):
                continue
            dxy = bl.points_utm - np.array([ax_utm, ay_utm], dtype=np.float64)
            d2 = dxy[:, 0] * dxy[:, 0] + dxy[:, 1] * dxy[:, 1]
            idx = int(np.argmin(d2))
            dist = math.sqrt(float(d2[idx]))
            if dist > search_radius_m:
                continue
            h_lane = float(bl.headings_rad[idx])
            if abs(wrap_angle(h_lane - ayaw_utm)) > max_heading_diff_rad:
                continue
            # Signed lateral position of lane centerline relative to agent in lane tangent frame
            pt = bl.points_utm[idx]
            dx_p = float(pt[0] - ax_utm)
            dy_p = float(pt[1] - ay_utm)
            lat_offset = -dx_p * math.sin(h_lane) + dy_p * math.cos(h_lane)
            matches.append((dist, lat_offset, h_lane, bl))

        if not matches:
            return AgentMapLanePrior(
                matched=False,
                lane_heading_local_rad=agent_yaw_local,
                center_offset_in_lane_frame_m=0.0,
                lane_centers_in_lane_frame=(-3.75, 0.0, 3.75),
                lane_bounds_in_lane_frame=(-5.625, -1.875, 1.875, 5.625),
                current_lane_idx=1,
                has_left_lane=True,
                has_right_lane=True,
                is_lane_connector=False,
                speed_limit_mps=None,
                lateral_dist_to_centerline_m=0.0,
            )

        # Primary matched lane = closest heading-aligned baseline
        matches.sort(key=lambda item: item[0])
        best_dist, best_lat, best_h_utm, best_bl = matches[0]
        lane_heading_local = wrap_angle(best_h_utm - anchor_psi)

        # Check for real adjacent left (+2.2..+5.5 m) and right (-5.5..-2.2 m) parallel lanes
        left_candidates = [
            m[1] - best_lat
            for m in matches[1:]
            if 2.2 <= (m[1] - best_lat) <= 5.5 and abs(wrap_angle(m[2] - best_h_utm)) <= math.radians(20.0)
        ]
        right_candidates = [
            m[1] - best_lat
            for m in matches[1:]
            if -5.5 <= (m[1] - best_lat) <= -2.2 and abs(wrap_angle(m[2] - best_h_utm)) <= math.radians(20.0)
        ]

        has_left = len(left_candidates) > 0
        has_right = len(right_candidates) > 0

        # Build true lane center coordinates in the agent's matched-lane tangent frame
        # (centered so agent's matched lane center is at y = best_lat)
        centers: list[float] = []
        if has_right:
            centers.append(best_lat + float(max(right_candidates)))  # closest right lane
        cur_idx = len(centers)
        centers.append(best_lat)
        if has_left:
            centers.append(best_lat + float(min(left_candidates)))  # closest left lane

        # Construct monotonic lane bounds from centers
        bounds: list[float] = [centers[0] - 1.875]
        for i in range(len(centers) - 1):
            bounds.append(0.5 * (centers[i] + centers[i + 1]))
        bounds.append(centers[-1] + 1.875)

        return AgentMapLanePrior(
            matched=True,
            lane_heading_local_rad=lane_heading_local,
            center_offset_in_lane_frame_m=best_lat,
            lane_centers_in_lane_frame=tuple(centers),
            lane_bounds_in_lane_frame=tuple(bounds),
            current_lane_idx=cur_idx,
            has_left_lane=has_left,
            has_right_lane=has_right,
            is_lane_connector=best_bl.is_connector,
            speed_limit_mps=best_bl.speed_limit_mps,
            lateral_dist_to_centerline_m=round(best_dist, 4),
        )


def resolve_nuplan_gpkg_path(
    map_version: str,
    maps_root: str | Path = DEFAULT_NUPLAN_MAPS_DIR,
) -> Path:
    """Resolve ``map.gpkg`` file path for a nuPlan map name (e.g. ``us-nv-las-vegas-strip``)."""
    root = Path(maps_root)
    matches = sorted(glob.glob(str(root / map_version / "**" / "map.gpkg"), recursive=True))
    if not matches:
        raise FileNotFoundError(f"No map.gpkg found for {map_version} under {root}")
    return Path(matches[0])
