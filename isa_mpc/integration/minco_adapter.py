"""Dynamic MINCO constraint adapter (Layer 2 -> Dynamic MINCO main trajectory generator).

Exports planner-consumable linear half-plane exclusion constraints (n^T p >= b)
and per-step longitudinal safe speed upper bounds derived from multi-modal
``SafetyOccupancy`` tubes and 49 t truck dimensions. Dynamic MINCO uses these
to generate smooth trajectories without claiming articulated dynamic safety proof.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence

import numpy as np

from isa_mpc.interfaces.contracts import BehaviorMode, CoordinateFrame, SafetyOccupancy
from isa_mpc.truck.geometry import ArticulatedPose, TruckGeometryConfig


@dataclass(frozen=True)
class HalfplaneExclusion:
    """Linear spatial exclusion constraint ``normal @ [x, y] >= rhs`` at horizon ``step_idx``."""

    step_idx: int
    time_s: float
    agent_id: str
    mode_id: BehaviorMode
    mode_probability: float
    normal_xy: tuple[float, float]  # unit outward normal pointing from obstacle toward ego
    rhs_m: float                    # signed support offset including truck half-width & safety margin


@dataclass(frozen=True)
class MINCOConstraintBundle:
    timestamp: float
    valid_until_timestamp: float
    coordinate_frame: CoordinateFrame
    time_grid: np.ndarray
    max_speed_profile_mps: np.ndarray          # shape (T,)
    halfplane_constraints: tuple[HalfplaneExclusion, ...]
    y_min_corridor_m: Optional[float]
    y_max_corridor_m: Optional[float]
    n_source_occupancies: int


class DynamicMINCOAdapter:
    """Converts Layer 2 multi-modal ``SafetyOccupancy`` tubes into Dynamic MINCO constraints."""

    def __init__(
        self,
        geom: TruckGeometryConfig = TruckGeometryConfig(),
        activation_distance_m: float = 35.0,
        extra_safety_margin_m: float = 0.50,
        default_cruise_limit_mps: float = 22.22,  # 80 km/h heavy truck highway ceiling
    ) -> None:
        geom.validate()
        self.geom = geom
        self.activation_distance_m = float(activation_distance_m)
        self.extra_safety_margin_m = float(extra_safety_margin_m)
        self.default_cruise_limit_mps = float(default_cruise_limit_mps)

    def build_constraints(
        self,
        ref_poses: Sequence[ArticulatedPose],
        occupancies: Sequence[SafetyOccupancy],
        now: float,
        y_min_corridor_m: Optional[float] = None,
        y_max_corridor_m: Optional[float] = None,
        speed_limit_mps: Optional[float] = None,
    ) -> MINCOConstraintBundle:
        """Export time-aligned half-plane constraints & speed upper bounds (fail-closed on expiry)."""
        if len(ref_poses) < 2:
            raise ValueError("DynamicMINCOAdapter requires at least 2 reference poses")

        t0 = float(ref_poses[0].timestamp)
        tgrid = np.array([float(p.timestamp) - t0 for p in ref_poses], dtype=np.float64)
        t_len = len(ref_poses)
        v_ceil = self.default_cruise_limit_mps if speed_limit_mps is None else float(speed_limit_mps)
        max_speed = np.full(t_len, max(v_ceil, 0.0), dtype=np.float64)

        coord_frame = CoordinateFrame.MAP_ENU
        min_valid_until = float(now) + 0.64

        for occ in occupancies:
            occ.validate()
            if (not occ.validity) or float(now) > float(occ.valid_until_timestamp):
                raise ValueError(
                    f"DynamicMINCOAdapter refused expired/invalid occupancy: "
                    f"{occ.agent_id}:{occ.mode_id.value}"
                )
            coord_frame = occ.coordinate_frame
            min_valid_until = min(min_valid_until, float(occ.valid_until_timestamp))

        halfplanes: list[HalfplaneExclusion] = []
        ego_half_w = 0.5 * max(self.geom.tractor_width_m, self.geom.trailer_width_m)
        ego_inflation = ego_half_w + self.geom.localization_margin_m + self.extra_safety_margin_m

        for occ in occupancies:
            t_common = min(t_len, len(occ.occupancy_polygons))
            for idx in range(t_common):
                poly = occ.occupancy_polygons[idx]
                obs_center = np.mean(poly, axis=0)
                ego_pt = np.array([ref_poses[idx].x_tractor, ref_poses[idx].y_tractor], dtype=np.float64)
                vec = ego_pt - obs_center
                dist = float(np.linalg.norm(vec))
                if dist > self.activation_distance_m:
                    continue
                if dist < 1e-6:
                    normal = np.array([-1.0, 0.0], dtype=np.float64)
                else:
                    normal = vec / dist

                # Support value of obstacle polygon along outward normal + ego inflation
                obs_support = float(np.max(poly @ normal))
                rhs = obs_support + ego_inflation
                halfplanes.append(
                    HalfplaneExclusion(
                        step_idx=idx,
                        time_s=float(tgrid[idx]),
                        agent_id=occ.agent_id,
                        mode_id=occ.mode_id,
                        mode_probability=float(occ.mode_probability),
                        normal_xy=(round(float(normal[0]), 6), round(float(normal[1]), 6)),
                        rhs_m=round(rhs, 4),
                    )
                )

                # If obstacle occupies ego's forward lane corridor ahead, tighten longitudinal speed cap
                obs_min_x = float(np.min(poly[:, 0]))
                obs_min_y = float(np.min(poly[:, 1]))
                obs_max_y = float(np.max(poly[:, 1]))
                ego_y = float(ref_poses[idx].y_tractor)
                ego_x = float(ref_poses[idx].x_tractor)
                if (obs_min_y - ego_half_w <= ego_y <= obs_max_y + ego_half_w) and (obs_min_x > ego_x):
                    front_gap = max(obs_min_x - (ego_x + self.geom.tractor_wheelbase_m + self.geom.tractor_front_overhang_m), 0.0)
                    # Conservative 2.0 s time-headway speed ceiling
                    v_safe = max(0.0, front_gap / 2.0)
                    max_speed[idx] = min(max_speed[idx], v_safe)

        return MINCOConstraintBundle(
            timestamp=float(now),
            valid_until_timestamp=min_valid_until,
            coordinate_frame=coord_frame,
            time_grid=tgrid,
            max_speed_profile_mps=max_speed,
            halfplane_constraints=tuple(halfplanes),
            y_min_corridor_m=y_min_corridor_m,
            y_max_corridor_m=y_max_corridor_m,
            n_source_occupancies=len(occupancies),
        )
