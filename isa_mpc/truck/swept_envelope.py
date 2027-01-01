"""49 t articulated truck dynamic swept envelope, curb check, and Layer 2 safety evaluator.

Produces:
- ``TruckSweptEnvelope``: instantaneous + continuous swept convex hulls for BOTH
  tractor and semi-trailer across the planning horizon.
- ``compute_offtracking_and_swingout``: exact trailer off-tracking (内轮差) and
  rear tail swing-out (挂车外摆) metrics.
- ``CurbIntrusionReport``: road-curb intrusion check over tractor & trailer swept hulls.
- ``InteractionSafetyEvaluator``: exact SAT collision & minimum clearance check between
  the articulated truck swept envelope and every surrounding agent's multi-modal
  ``SafetyOccupancy`` tubes, outputting planner-consumable ``InteractionSafetyReport``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence

import numpy as np

from isa_mpc.interfaces.contracts import BehaviorMode, SafetyOccupancy
from isa_mpc.occupancy.polygon_occupancy import (
    aabb_min_distance,
    polygon_aabb,
    polygon_min_distance,
    polygons_intersect,
    swept_convex_hull,
)
from isa_mpc.truck.articulated_model import (
    DynamicArticulatedModel,
    DynamicFeasibilityReport,
)
from isa_mpc.truck.geometry import (
    ArticulatedPose,
    TruckGeometryConfig,
    compute_hitch_and_trailer_ref,
    compute_truck_polygons,
)


@dataclass(frozen=True)
class TruckSweptEnvelope:
    time_grid: np.ndarray
    poses: tuple[ArticulatedPose, ...]
    tractor_polygons: tuple[np.ndarray, ...]
    trailer_polygons: tuple[np.ndarray, ...]
    tractor_swept_hulls: tuple[np.ndarray, ...]  # len T: [t, t+1] swept hull (last = instant)
    trailer_swept_hulls: tuple[np.ndarray, ...]  # len T: [t, t+1] swept hull (last = instant)


@dataclass(frozen=True)
class CurbIntrusionReport:
    intruded: bool
    tractor_intruded: bool
    trailer_intruded: bool
    max_intrusion_depth_m: float
    worst_step_index: int
    worst_body: str  # "none" | "tractor" | "trailer"


@dataclass(frozen=True)
class ConflictDetail:
    agent_id: str
    mode_id: BehaviorMode
    mode_probability: float
    collides: bool
    colliding_body: str          # "none" | "tractor" | "trailer" | "both"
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
    """Builds dual-rigid-body instantaneous & time-interval swept envelopes for a 49 t truck."""

    def __init__(self, geom: TruckGeometryConfig = TruckGeometryConfig()) -> None:
        geom.validate()
        self.geom = geom

    def build(
        self,
        poses: Sequence[ArticulatedPose],
        include_margins: bool = True,
    ) -> TruckSweptEnvelope:
        if len(poses) < 2:
            raise ValueError("SweptEnvelopeBuilder requires at least 2 poses")
        t0 = float(poses[0].timestamp)
        tgrid = np.array([float(p.timestamp) - t0 for p in poses], dtype=np.float64)
        if not np.all(np.diff(tgrid) > 0.0):
            raise ValueError("Pose timestamps must be strictly increasing")

        tr_polys: list[np.ndarray] = []
        tl_polys: list[np.ndarray] = []
        for p in poses:
            tr_p, tl_p = compute_truck_polygons(p, self.geom, include_margins=include_margins)
            tr_polys.append(tr_p)
            tl_polys.append(tl_p)

        t_len = len(poses)
        tr_swept: list[np.ndarray] = []
        tl_swept: list[np.ndarray] = []
        for idx in range(t_len):
            if idx + 1 < t_len:
                tr_swept.append(swept_convex_hull(tr_polys[idx], tr_polys[idx + 1]))
                tl_swept.append(swept_convex_hull(tl_polys[idx], tl_polys[idx + 1]))
            else:
                tr_swept.append(tr_polys[idx])
                tl_swept.append(tl_polys[idx])

        return TruckSweptEnvelope(
            time_grid=tgrid,
            poses=tuple(poses),
            tractor_polygons=tuple(tr_polys),
            trailer_polygons=tuple(tl_polys),
            tractor_swept_hulls=tuple(tr_swept),
            trailer_swept_hulls=tuple(tl_swept),
        )


def compute_offtracking_and_swingout(
    poses: Sequence[ArticulatedPose],
    geom: TruckGeometryConfig,
) -> dict[str, float]:
    """Quantify true curve trailer off-tracking (内轮差) and rear tail swing-out (挂车外摆).

    - ``max_offtracking_m``: maximum shortest distance from trailer axle-group positions
      (after the tractor has traveled at least ``trailer_wheelbase_m`` so initial straight
      offset behind ``poses[0]`` is excluded) to the tractor rear-axle path.
    - ``max_tail_swingout_m``: maximum lateral excursion of the trailer rear-bumper
      outer corners relative to the trailer axle-group swept path (induced by rear overhang
      ``trailer_rear_overhang_m`` during turning).
    - ``max_swept_corridor_half_width_m``: maximum lateral offset of trailer rear corners
      in the instantaneous tractor body frame (total articulation sweep).
    """
    tractor_pts = np.array([[p.x_tractor, p.y_tractor] for p in poses], dtype=np.float64)
    trailer_axle_pts = np.array(
        [compute_hitch_and_trailer_ref(p, geom)[1] for p in poses],
        dtype=np.float64,
    )

    # Cumulative arc length along tractor path to exclude initial t=0 trailer-behind-start offset
    seg_lens = np.linalg.norm(np.diff(tractor_pts, axis=0), axis=-1) if len(poses) > 1 else np.zeros(0)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    min_s = geom.trailer_wheelbase_m + geom.trailer_rear_overhang_m

    offtracks: list[float] = []
    for idx, pt in enumerate(trailer_axle_pts):
        if cum_s[idx] < min_s:
            continue
        dists = np.linalg.norm(tractor_pts - pt[None, :], axis=-1)
        offtracks.append(float(np.min(dists)))

    hw = 0.5 * geom.trailer_width_m
    rear_oh = geom.trailer_rear_overhang_m
    tail_swingouts: list[float] = []
    tractor_frame_spans: list[float] = []
    for idx, p in enumerate(poses):
        _, tl_poly = compute_truck_polygons(p, geom, include_margins=False)
        rear_corners = tl_poly[[0, 3]]  # rear-right and rear-left corners of trailer bumper

        # 1) Total articulation lateral excursion in tractor body frame
        c1, s1 = math.cos(p.psi_tractor), math.sin(p.psi_tractor)
        rel_tr = rear_corners - np.array([p.x_tractor, p.y_tractor], dtype=np.float64)
        lat_tr = -rel_tr[:, 0] * s1 + rel_tr[:, 1] * c1
        tractor_frame_spans.append(max(float(np.max(np.abs(lat_tr))) - hw, 0.0))

        # 2) Pure rear-overhang tail swing-out beyond the trailer axle-group swept path
        if cum_s[idx] >= min_s:
            for corner in rear_corners:
                d_to_axle_path = float(np.min(np.linalg.norm(trailer_axle_pts - corner[None, :], axis=-1)))
                tail_swingouts.append(max(d_to_axle_path - hw, 0.0))

    max_gamma = max(abs(p.articulation_angle_rad) for p in poses)
    return {
        "max_offtracking_m": round(max(offtracks) if offtracks else 0.0, 4),
        "max_tail_swingout_m": round(max(tail_swingouts) if tail_swingouts else 0.0, 4),
        "max_tractor_frame_trailer_excursion_m": round(max(tractor_frame_spans) if tractor_frame_spans else 0.0, 4),
        "max_articulation_deg": round(math.degrees(max_gamma), 3),
        "trailer_rear_overhang_m": rear_oh,
    }


def check_corridor_curb_intrusion(
    envelope: TruckSweptEnvelope,
    y_min_curb: Optional[float] = None,
    y_max_curb: Optional[float] = None,
    forbidden_polygons: Sequence[np.ndarray] = (),
) -> CurbIntrusionReport:
    """Check tractor & trailer swept envelopes against road curbs and forbidden curb islands."""
    tr_hit = False
    tl_hit = False
    max_depth = 0.0
    worst_step = -1
    worst_body = "none"

    for idx in range(len(envelope.poses)):
        for body_name, hull in (
            ("tractor", envelope.tractor_swept_hulls[idx]),
            ("trailer", envelope.trailer_swept_hulls[idx]),
        ):
            depth = 0.0
            if y_min_curb is not None:
                min_y = float(np.min(hull[:, 1]))
                if min_y < y_min_curb:
                    depth = max(depth, y_min_curb - min_y)
            if y_max_curb is not None:
                max_y = float(np.max(hull[:, 1]))
                if max_y > y_max_curb:
                    depth = max(depth, max_y - y_max_curb)
            for fpoly in forbidden_polygons:
                if polygons_intersect(hull, fpoly):
                    depth = max(depth, 0.05)  # explicit non-zero intrusion flag
            if depth > 0.0:
                if body_name == "tractor":
                    tr_hit = True
                else:
                    tl_hit = True
                if depth > max_depth:
                    max_depth = depth
                    worst_step = idx
                    worst_body = body_name

    return CurbIntrusionReport(
        intruded=tr_hit or tl_hit,
        tractor_intruded=tr_hit,
        trailer_intruded=tl_hit,
        max_intrusion_depth_m=round(max_depth, 4),
        worst_step_index=worst_step,
        worst_body=worst_body,
    )


class InteractionSafetyEvaluator:
    """Evaluates articulated truck swept envelope against multi-modal surrounding occupancies."""

    def __init__(
        self,
        geom: TruckGeometryConfig = TruckGeometryConfig(),
        dyn_model: Optional[DynamicArticulatedModel] = None,
        min_safe_clearance_m: float = 0.50,
    ) -> None:
        self.geom = geom
        self.dyn_model = dyn_model or DynamicArticulatedModel(geom=geom)
        self.min_safe_clearance_m = float(min_safe_clearance_m)

    def evaluate(
        self,
        envelope: TruckSweptEnvelope,
        surrounding_occupancies: Sequence[SafetyOccupancy],
        now: float,
        mu_friction: float = 0.85,
        y_min_curb: Optional[float] = None,
        y_max_curb: Optional[float] = None,
        forbidden_polygons: Sequence[np.ndarray] = (),
    ) -> InteractionSafetyReport:
        """Check SAT collision, clearance, curb intrusion, and 49 t dynamic feasibility."""
        failure_reasons: list[str] = []

        # 1. Fail-closed expiry gate on every surrounding SafetyOccupancy
        for occ in surrounding_occupancies:
            occ.validate()
            if (not occ.validity) or float(now) > float(occ.valid_until_timestamp):
                failure_reasons.append(
                    f"expired_or_invalid_occupancy:{occ.agent_id}:{occ.mode_id.value}"
                )

        # 2. Dynamic feasibility check (49 t lateral/yaw/articulation/braking)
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
                    f"curb_intrusion:{curb_report.worst_body}@step{curb_report.worst_step_index}"
                    f"(depth={curb_report.max_intrusion_depth_m:.2f}m)"
                )

        # 4. Exact SAT collision & minimum clearance against every surrounding agent/mode tube
        conflicts: list[ConflictDetail] = []
        global_min_clear = math.inf
        earliest_time: Optional[float] = None
        any_collision = False

        t_truck = len(envelope.poses)
        # Precompute tractor & trailer swept hull AABBs once per evaluation
        tr_aabbs = [polygon_aabb(envelope.tractor_swept_hulls[i]) for i in range(t_truck)]
        tl_aabbs = [polygon_aabb(envelope.trailer_swept_hulls[i]) for i in range(t_truck)]

        for occ in surrounding_occupancies:
            t_common = min(t_truck, len(occ.occupancy_polygons))
            min_d = math.inf
            first_step: Optional[int] = None
            first_body = "none"

            for idx in range(t_common):
                sv_poly = occ.occupancy_polygons[idx]
                sv_aabb = polygon_aabb(sv_poly)
                # Broad-phase prune: only need exact distance if closer than current min_d or safe threshold
                bound = max(min_d, self.min_safe_clearance_m) if math.isfinite(min_d) else math.inf

                d_tr_lb = aabb_min_distance(tr_aabbs[idx], sv_aabb)
                if d_tr_lb > bound:
                    tr_d = d_tr_lb
                else:
                    tr_d = polygon_min_distance(
                        envelope.tractor_swept_hulls[idx],
                        sv_poly,
                        upper_bound_m=bound,
                        aabb_a=tr_aabbs[idx],
                        aabb_b=sv_aabb,
                    )

                tl_bound = min(bound, tr_d)
                d_tl_lb = aabb_min_distance(tl_aabbs[idx], sv_aabb)
                if d_tl_lb > tl_bound:
                    tl_d = d_tl_lb
                else:
                    tl_d = polygon_min_distance(
                        envelope.trailer_swept_hulls[idx],
                        sv_poly,
                        upper_bound_m=tl_bound,
                        aabb_a=tl_aabbs[idx],
                        aabb_b=sv_aabb,
                    )

                step_d = min(tr_d, tl_d)
                if step_d < min_d:
                    min_d = step_d
                if step_d <= 0.0 and first_step is None:
                    first_step = idx
                    if tr_d <= 0.0 and tl_d <= 0.0:
                        first_body = "both"
                    elif tr_d <= 0.0:
                        first_body = "tractor"
                    else:
                        first_body = "trailer"

            collides = first_step is not None
            conflict_t = float(envelope.time_grid[first_step]) if first_step is not None else None
            if collides:
                any_collision = True
                if earliest_time is None or (conflict_t is not None and conflict_t < earliest_time):
                    earliest_time = conflict_t
                failure_reasons.append(
                    f"collision:{occ.agent_id}:{occ.mode_id.value}({first_body}@t={conflict_t:.2f}s)"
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
                    colliding_body=first_body,
                    min_clearance_m=round(min_d, 4) if math.isfinite(min_d) else 1e6,
                    earliest_conflict_step=first_step,
                    earliest_conflict_time_s=round(conflict_t, 3) if conflict_t is not None else None,
                )
            )

        # 5. Conservative recommended max longitudinal speed cap for Layer 3 planners
        v0 = max(float(envelope.poses[0].v_mps), 0.0)
        a_brake_max = dyn_report.max_available_decel_mps2
        if any_collision and earliest_time is not None:
            # Target stopping before earliest conflict minus brake reaction time
            t_avail = max(earliest_time - self.dyn_model.dyn.brake_reaction_time_s, 0.0)
            v_cap = min(v0, max(0.0, a_brake_max * t_avail * 0.5))
        elif global_min_clear < self.min_safe_clearance_m:
            v_cap = max(0.0, v0 * 0.7)
        elif not dyn_report.feasible:
            # Reduce speed to satisfy lateral acceleration limit ay_lim = v^2 / R
            ratio = math.sqrt(
                dyn_report.ay_limit_mps2
                / max(max(dyn_report.max_abs_ay_tractor_mps2, dyn_report.max_abs_ay_trailer_mps2), 1e-3)
            )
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
