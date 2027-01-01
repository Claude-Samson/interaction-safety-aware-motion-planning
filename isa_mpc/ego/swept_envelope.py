"""Single-rigid-body passenger car dynamic swept envelope, curb check, and Layer 2 safety evaluator.

Produces:
- ``EgoSweptEnvelope``: instantaneous polygons + continuous time-interval swept convex hulls.
- ``compute_turn_sweep_metrics``: front-overhang outer swing and rear-axle inner sweep width.
- ``CurbIntrusionReport``: road-curb & forbidden-polygon intrusion check over swept hulls.
- ``InteractionSafetyEvaluator``: broad-phase AABB + exact vectorized SAT collision &
  minimum clearance check between the ego swept envelope and every surrounding agent's
  multi-modal ``SafetyOccupancy`` tubes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence

import numpy as np

from isa_mpc.ego.geometry import EgoGeometryConfig, EgoPose, compute_ego_polygon
from isa_mpc.ego.vehicle_model import DynamicBicycleModel, DynamicFeasibilityReport
from isa_mpc.interfaces.contracts import BehaviorMode, SafetyOccupancy
from isa_mpc.occupancy.polygon_occupancy import (
    aabb_min_distance,
    polygon_aabb,
    polygon_min_distance,
    polygons_intersect,
    swept_convex_hull,
)


@dataclass(frozen=True)
class EgoSweptEnvelope:
    time_grid: np.ndarray
    poses: tuple[EgoPose, ...]
    ego_polygons: tuple[np.ndarray, ...]
    ego_swept_hulls: tuple[np.ndarray, ...]  # len T: [t, t+1] swept hull (last = instant)


@dataclass(frozen=True)
class CurbIntrusionReport:
    intruded: bool
    max_intrusion_depth_m: float
    worst_step_index: int


@dataclass(frozen=True)
class ConflictDetail:
    agent_id: str
    mode_id: BehaviorMode
    mode_probability: float
    collides: bool
    min_clearance_m: float
    earliest_conflict_step: Optional[int]
    earliest_conflict_time_s: Optional[float]


@dataclass(frozen=True)
class InteractionSafetyReport:
    is_safe: bool
    any_collision: bool
    min_clearance_m: float
    earliest_conflict_time_s: Optional[float]
    recommended_max_speed_mps: float
    curb_report: Optional[CurbIntrusionReport]
    dynamic_report: DynamicFeasibilityReport
    conflicts: tuple[ConflictDetail, ...]
    failure_reasons: tuple[str, ...]


class SweptEnvelopeBuilder:
    """Builds instantaneous & continuous time-interval swept envelopes for a passenger car."""

    def __init__(self, geom: EgoGeometryConfig = EgoGeometryConfig()) -> None:
        geom.validate()
        self.geom = geom

    def build(
        self,
        poses: Sequence[EgoPose],
        include_margins: bool = True,
    ) -> EgoSweptEnvelope:
        if len(poses) < 2:
            raise ValueError("SweptEnvelopeBuilder requires at least 2 poses")
        t0 = float(poses[0].timestamp)
        tgrid = np.array([float(p.timestamp) - t0 for p in poses], dtype=np.float64)
        if not np.all(np.diff(tgrid) > 0.0):
            raise ValueError("Pose timestamps must be strictly increasing")

        polys = [compute_ego_polygon(p, self.geom, include_margins=include_margins) for p in poses]
        t_len = len(poses)
        swept: list[np.ndarray] = []
        for idx in range(t_len):
            if idx + 1 < t_len:
                swept.append(swept_convex_hull(polys[idx], polys[idx + 1]))
            else:
                swept.append(polys[idx])

        return EgoSweptEnvelope(
            time_grid=tgrid,
            poses=tuple(poses),
            ego_polygons=tuple(polys),
            ego_swept_hulls=tuple(swept),
        )


def compute_turn_sweep_metrics(
    poses: Sequence[EgoPose],
    geom: EgoGeometryConfig,
) -> dict[str, float]:
    """Compute passenger car turning swept path metrics (front/rear overhang sweep & turn radius)."""
    rear_pts = np.array([[p.x, p.y] for p in poses], dtype=np.float64)
    seg_lens = np.linalg.norm(np.diff(rear_pts, axis=0), axis=-1) if len(poses) > 1 else np.zeros(0)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_s = float(cum_s[-1]) if cum_s.size > 0 else 0.0
    hw = 0.5 * geom.width_m

    max_front_outer_offset = 0.0
    max_rear_outer_offset = 0.0
    max_steer_deg = max((math.degrees(abs(p.delta_rad)) for p in poses), default=0.0)

    for idx, p in enumerate(poses):
        poly = compute_ego_polygon(p, geom, include_margins=False)
        # poly order: [rear-right, front-right, front-left, rear-left]
        # Exclude start/end longitudinal overhang artifacts beyond traveled rear-axle arc
        if cum_s[idx] <= total_s - geom.rear_axle_to_front_bumper_m:
            for corner in poly[[1, 2]]:
                d = float(np.min(np.linalg.norm(rear_pts - corner[None, :], axis=-1)))
                max_front_outer_offset = max(max_front_outer_offset, max(d - hw, 0.0))
        if cum_s[idx] >= geom.rear_overhang_m:
            for corner in poly[[0, 3]]:
                d = float(np.min(np.linalg.norm(rear_pts - corner[None, :], axis=-1)))
                max_rear_outer_offset = max(max_rear_outer_offset, max(d - hw, 0.0))

    min_turn_radius = (
        geom.wheelbase_m / math.tan(max(math.radians(max_steer_deg), 1e-4))
        if max_steer_deg > 0.1
        else math.inf
    )
    return {
        "max_front_overhang_swing_m": round(max_front_outer_offset, 4),
        "max_rear_overhang_swing_m": round(max_rear_outer_offset, 4),
        "max_steer_deg": round(max_steer_deg, 3),
        "min_rear_axle_turn_radius_m": round(min_turn_radius, 3) if math.isfinite(min_turn_radius) else 1e6,
    }


def check_corridor_curb_intrusion(
    envelope: EgoSweptEnvelope,
    y_min_curb: Optional[float] = None,
    y_max_curb: Optional[float] = None,
    forbidden_polygons: Sequence[np.ndarray] = (),
) -> CurbIntrusionReport:
    """Check ego swept hulls against lateral road curbs and forbidden obstacle islands."""
    intruded = False
    max_depth = 0.0
    worst_step = -1

    for idx, hull in enumerate(envelope.ego_swept_hulls):
        depth = 0.0
        if y_min_curb is not None:
            min_y = float(hull[:, 1].min())
            if min_y < y_min_curb:
                depth = max(depth, y_min_curb - min_y)
        if y_max_curb is not None:
            max_y = float(hull[:, 1].max())
            if max_y > y_max_curb:
                depth = max(depth, max_y - y_max_curb)
        for fpoly in forbidden_polygons:
            if polygons_intersect(hull, fpoly):
                depth = max(depth, 0.05)
        if depth > 0.0:
            intruded = True
            if depth > max_depth:
                max_depth = depth
                worst_step = idx

    return CurbIntrusionReport(
        intruded=intruded,
        max_intrusion_depth_m=round(max_depth, 4),
        worst_step_index=worst_step,
    )


class InteractionSafetyEvaluator:
    """Evaluates passenger car swept envelope against multi-modal surrounding occupancies."""

    def __init__(
        self,
        geom: EgoGeometryConfig = EgoGeometryConfig(),
        dyn_model: Optional[DynamicBicycleModel] = None,
        min_safe_clearance_m: float = 0.45,
    ) -> None:
        self.geom = geom
        self.dyn_model = dyn_model or DynamicBicycleModel(geom=geom)
        self.min_safe_clearance_m = float(min_safe_clearance_m)

    def evaluate(
        self,
        envelope: EgoSweptEnvelope,
        surrounding_occupancies: Sequence[SafetyOccupancy],
        now: float,
        mu_friction: float = 0.85,
        y_min_curb: Optional[float] = None,
        y_max_curb: Optional[float] = None,
        forbidden_polygons: Sequence[np.ndarray] = (),
    ) -> InteractionSafetyReport:
        """Check broad-phase + exact SAT collision, clearance, curb intrusion, and dynamics."""
        failure_reasons: list[str] = []

        # 1. Fail-closed expiry gate on every surrounding SafetyOccupancy
        for occ in surrounding_occupancies:
            occ.validate()
            if (not occ.validity) or float(now) > float(occ.valid_until_timestamp):
                failure_reasons.append(
                    f"expired_or_invalid_occupancy:{occ.agent_id}:{occ.mode_id.value}"
                )

        # 2. Dynamic feasibility check (0-120 km/h passenger car lateral/yaw/friction limits)
        dyn_report = self.dyn_model.check_dynamic_feasibility(envelope.poses, mu_friction=mu_friction)
        if not dyn_report.feasible:
            failure_reasons.extend(dyn_report.violations)

        # 3. Curb intrusion check
        curb_report: Optional[CurbIntrusionReport] = None
        if y_min_curb is not None or y_max_curb is not None or len(forbidden_polygons) > 0:
            curb_report = check_corridor_curb_intrusion(
                envelope,
                y_min_curb=y_min_curb,
                y_max_curb=y_max_curb,
                forbidden_polygons=forbidden_polygons,
            )
            if curb_report.intruded:
                failure_reasons.append(
                    f"curb_intrusion@step{curb_report.worst_step_index}"
                    f"(depth={curb_report.max_intrusion_depth_m:.2f}m)"
                )

        # 4. Broad-phase AABB + exact vectorized SAT against every surrounding agent/mode tube
        conflicts: list[ConflictDetail] = []
        global_min_clear = math.inf
        earliest_time: Optional[float] = None
        any_collision = False

        t_ego = len(envelope.poses)
        ego_aabbs = [polygon_aabb(envelope.ego_swept_hulls[i]) for i in range(t_ego)]

        for occ in surrounding_occupancies:
            t_common = min(t_ego, len(occ.occupancy_polygons))
            min_d = math.inf
            first_step: Optional[int] = None

            for idx in range(t_common):
                sv_poly = occ.occupancy_polygons[idx]
                sv_aabb = polygon_aabb(sv_poly)
                bound = max(min_d, self.min_safe_clearance_m) if math.isfinite(min_d) else math.inf

                d_lb = aabb_min_distance(ego_aabbs[idx], sv_aabb)
                if d_lb > bound:
                    step_d = d_lb
                else:
                    step_d = polygon_min_distance(
                        envelope.ego_swept_hulls[idx],
                        sv_poly,
                        upper_bound_m=bound,
                        aabb_a=ego_aabbs[idx],
                        aabb_b=sv_aabb,
                    )

                if step_d < min_d:
                    min_d = step_d
                if step_d <= 0.0 and first_step is None:
                    first_step = idx

            collides = first_step is not None
            conflict_t = float(envelope.time_grid[first_step]) if first_step is not None else None
            if collides:
                any_collision = True
                if earliest_time is None or (conflict_t is not None and conflict_t < earliest_time):
                    earliest_time = conflict_t
                failure_reasons.append(
                    f"collision:{occ.agent_id}:{occ.mode_id.value}(@t={conflict_t:.2f}s)"
                )
            elif min_d < self.min_safe_clearance_m:
                failure_reasons.append(
                    f"low_clearance:{occ.agent_id}:{occ.mode_id.value}({min_d:.2f}m<{self.min_safe_clearance_m:.2f}m)"
                )

            if min_d < global_min_clear:
                global_min_clear = min_d

            conflicts.append(
                ConflictDetail(
                    agent_id=occ.agent_id,
                    mode_id=occ.mode_id,
                    mode_probability=float(occ.mode_probability),
                    collides=collides,
                    min_clearance_m=round(min_d, 4) if math.isfinite(min_d) else 1e6,
                    earliest_conflict_step=first_step,
                    earliest_conflict_time_s=round(conflict_t, 3) if conflict_t is not None else None,
                )
            )

        # 5. Conservative recommended max longitudinal speed cap for Layer 3 planners
        v0 = max(float(envelope.poses[0].v_mps), 0.0)
        a_brake_max = dyn_report.max_available_decel_mps2
        if any_collision and earliest_time is not None:
            t_avail = max(earliest_time - self.dyn_model.dyn.brake_reaction_time_s, 0.0)
            v_cap = min(v0, max(0.0, a_brake_max * t_avail * 0.5))
        elif global_min_clear < self.min_safe_clearance_m:
            v_cap = max(0.0, v0 * 0.7)
        elif not dyn_report.feasible:
            ratio = math.sqrt(dyn_report.ay_limit_mps2 / max(dyn_report.max_abs_ay_mps2, 1e-3))
            v_cap = max(0.0, min(v0, v0 * min(ratio, 0.9)))
        else:
            v_cap = v0

        is_safe = len(failure_reasons) == 0
        return InteractionSafetyReport(
            is_safe=is_safe,
            any_collision=any_collision,
            min_clearance_m=round(global_min_clear, 4) if math.isfinite(global_min_clear) else 1e6,
            earliest_conflict_time_s=round(earliest_time, 3) if earliest_time is not None else None,
            recommended_max_speed_mps=round(v_cap, 3),
            curb_report=curb_report,
            dynamic_report=dyn_report,
            conflicts=tuple(conflicts),
            failure_reasons=tuple(failure_reasons),
        )
