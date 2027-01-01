"""Dual-rigid-body geometry for a 49 t single-articulated tractor + semi-trailer.

Target configuration (engineering reference defaults; replace via OEM calibration):
- Total gross combination mass: ~49 t
- Tractor length: ~7.5 m (front overhang 1.5 m + wheelbase 4.2 m + rear overhang 1.8 m)
- Semi-trailer length: ~13.0 m (front overhang ahead of kingpin 1.5 m + kingpin-to-axle-group 8.2 m + rear overhang 3.3 m)
- Combination overall length (straight, with fifth-wheel offset +0.35 m): ~18.65 m – 20.5 m depending on tractor-trailer gap
- Vehicle width: 2.55 m (standard heavy commercial truck width)
- Single articulation joint (fifth-wheel hitch); NOT a multi-trailer road train.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from isa_mpc.occupancy.polygon_occupancy import oriented_box_polygon


def wrap_angle(angle_rad: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return float((angle_rad + math.pi) % (2.0 * math.pi) - math.pi)


@dataclass(frozen=True)
class TruckGeometryConfig:
    # Calibration provenance tag (must be replaced with OEM chassis sheet before field deployment)
    calibration_source: str = "engineering_reference_pending_oem"

    # Tractor dimensions [m] (reference point = tractor rear drive-axle center)
    tractor_wheelbase_m: float = 4.20       # L1: front steer axle to rear drive-axle center
    tractor_front_overhang_m: float = 1.50  # ahead of front steer axle
    tractor_rear_overhang_m: float = 1.80   # behind rear drive-axle center (total tractor = 7.50 m)
    tractor_width_m: float = 2.55

    # Fifth-wheel hitch longitudinal offset relative to tractor rear drive-axle center (+ = forward)
    hitch_offset_x_m: float = 0.35

    # Semi-trailer dimensions [m] (reference point = trailer axle-group center)
    trailer_wheelbase_m: float = 8.20       # L2: kingpin to trailer axle-group center
    trailer_front_overhang_m: float = 1.50  # ahead of kingpin
    trailer_rear_overhang_m: float = 3.30   # behind trailer axle-group center (total trailer = 13.00 m)
    trailer_width_m: float = 2.55

    # Kinematic steering & articulation safety limits
    max_steer_angle_rad: float = 0.65       # ~37.2 deg front wheel angle (low-speed maneuver)
    max_articulation_angle_rad: float = 1.22  # ~70 deg mechanical jackknife stop

    # Conservative geometric margins (localization + perception/model envelope buffer)
    localization_margin_m: float = 0.15
    body_model_margin_m: float = 0.10

    @property
    def tractor_length_m(self) -> float:
        return self.tractor_front_overhang_m + self.tractor_wheelbase_m + self.tractor_rear_overhang_m

    @property
    def trailer_length_m(self) -> float:
        return self.trailer_front_overhang_m + self.trailer_wheelbase_m + self.trailer_rear_overhang_m

    @property
    def overall_straight_length_m(self) -> float:
        """Distance from tractor front bumper to trailer rear bumper when gamma = 0."""
        front_x = self.tractor_wheelbase_m + self.tractor_front_overhang_m
        rear_x = self.hitch_offset_x_m - self.trailer_wheelbase_m - self.trailer_rear_overhang_m
        return front_x - rear_x

    def validate(self) -> None:
        for fname in (
            "tractor_wheelbase_m",
            "tractor_front_overhang_m",
            "tractor_rear_overhang_m",
            "tractor_width_m",
            "trailer_wheelbase_m",
            "trailer_front_overhang_m",
            "trailer_rear_overhang_m",
            "trailer_width_m",
            "max_steer_angle_rad",
            "max_articulation_angle_rad",
        ):
            val = getattr(self, fname)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"TruckGeometryConfig.{fname} must be > 0, got {val}")
        if not (-self.tractor_rear_overhang_m < self.hitch_offset_x_m < self.tractor_wheelbase_m):
            raise ValueError("hitch_offset_x_m must lie within the tractor chassis")
        if self.localization_margin_m < 0.0 or self.body_model_margin_m < 0.0:
            raise ValueError("Geometric margins must be >= 0")


@dataclass(frozen=True)
class ArticulatedPose:
    """Instantaneous pose of the single-articulated tractor + semi-trailer."""

    timestamp: float
    x_tractor: float      # tractor rear-axle reference x [m]
    y_tractor: float      # tractor rear-axle reference y [m]
    psi_tractor: float    # tractor heading [rad]
    psi_trailer: float    # trailer heading [rad]
    v_mps: float          # longitudinal speed [m/s]
    delta_rad: float = 0.0
    yaw_rate_tractor: float = 0.0
    yaw_rate_trailer: float = 0.0
    ax_mps2: float = 0.0
    ay_tractor_mps2: float = 0.0
    ay_trailer_mps2: float = 0.0

    @property
    def articulation_angle_rad(self) -> float:
        """Signed articulation angle gamma = wrap(psi_tractor - psi_trailer) [rad]."""
        return wrap_angle(self.psi_tractor - self.psi_trailer)


def compute_hitch_and_trailer_ref(
    pose: ArticulatedPose,
    geom: TruckGeometryConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Return world coordinates ``(p_hitch, p_trailer_axle)`` each of shape ``(2,)``."""
    c1, s1 = math.cos(pose.psi_tractor), math.sin(pose.psi_tractor)
    c2, s2 = math.cos(pose.psi_trailer), math.sin(pose.psi_trailer)
    p_tractor = np.array([pose.x_tractor, pose.y_tractor], dtype=np.float64)
    p_hitch = p_tractor + geom.hitch_offset_x_m * np.array([c1, s1], dtype=np.float64)
    p_trailer = p_hitch - geom.trailer_wheelbase_m * np.array([c2, s2], dtype=np.float64)
    return p_hitch, p_trailer


def compute_truck_polygons(
    pose: ArticulatedPose,
    geom: TruckGeometryConfig,
    include_margins: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return world-frame oriented 4-corner CCW polygons ``(tractor_poly, trailer_poly)``."""
    margin = (geom.localization_margin_m + geom.body_model_margin_m) if include_margins else 0.0

    # Tractor geometric center relative to tractor rear drive-axle center:
    # extends from -rear_overhang to +(wheelbase + front_overhang)
    tr_len = geom.tractor_length_m
    tr_center_offset = 0.5 * ((geom.tractor_wheelbase_m + geom.tractor_front_overhang_m) - geom.tractor_rear_overhang_m)
    c1, s1 = math.cos(pose.psi_tractor), math.sin(pose.psi_tractor)
    tr_cx = pose.x_tractor + tr_center_offset * c1
    tr_cy = pose.y_tractor + tr_center_offset * s1
    tractor_poly = oriented_box_polygon(
        cx=tr_cx,
        cy=tr_cy,
        yaw=pose.psi_tractor,
        length=tr_len + 2.0 * margin,
        width=geom.tractor_width_m + 2.0 * margin,
    )

    # Trailer geometric center relative to trailer axle-group reference point:
    # extends from -trailer_rear_overhang to +(trailer_wheelbase + trailer_front_overhang)
    _, p_trailer = compute_hitch_and_trailer_ref(pose, geom)
    tl_len = geom.trailer_length_m
    tl_center_offset = 0.5 * ((geom.trailer_wheelbase_m + geom.trailer_front_overhang_m) - geom.trailer_rear_overhang_m)
    c2, s2 = math.cos(pose.psi_trailer), math.sin(pose.psi_trailer)
    tl_cx = float(p_trailer[0]) + tl_center_offset * c2
    tl_cy = float(p_trailer[1]) + tl_center_offset * s2
    trailer_poly = oriented_box_polygon(
        cx=tl_cx,
        cy=tl_cy,
        yaw=pose.psi_trailer,
        length=tl_len + 2.0 * margin,
        width=geom.trailer_width_m + 2.0 * margin,
    )
    return tractor_poly, trailer_poly
