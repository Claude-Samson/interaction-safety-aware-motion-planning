"""Single-rigid-body L4 passenger car geometry & reference frames.

Default dimensions correspond to a standard mid-to-full-size L4 passenger sedan/SUV
(length 4.80 m, width 1.90 m, wheelbase 2.85 m), configurable for any target vehicle.
Reference origin is the rear-axle center ``(x, y)`` with heading ``psi`` (CCW from +x).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def wrap_angle(angle_rad: float) -> float:
    """Wrap angle to ``(-pi, pi]``."""
    return float((angle_rad + math.pi) % (2.0 * math.pi) - math.pi)


@dataclass(frozen=True)
class EgoGeometryConfig:
    """Single-rigid-body passenger car geometry & safety margins (meters / radians)."""

    # Standard L4 passenger car reference geometry (4.80 m x 1.90 m, wheelbase 2.85 m)
    length_m: float = 4.80
    width_m: float = 1.90
    wheelbase_m: float = 2.85
    front_overhang_m: float = 0.95
    rear_overhang_m: float = 1.00

    # Steering limit
    max_steer_angle_rad: float = 0.60  # ~34.4 deg front-wheel steer

    # Planning-time localization & lateral/longitudinal control tracking margins
    localization_margin_m: float = 0.15
    control_tracking_margin_m: float = 0.10

    calibration_source: str = "passenger_car_reference_config"

    @property
    def rear_axle_to_front_bumper_m(self) -> float:
        return self.wheelbase_m + self.front_overhang_m

    @property
    def rear_axle_to_rear_bumper_m(self) -> float:
        return self.rear_overhang_m

    @property
    def rear_axle_to_center_m(self) -> float:
        return 0.5 * (self.rear_axle_to_front_bumper_m - self.rear_axle_to_rear_bumper_m)

    @property
    def total_margin_m(self) -> float:
        return self.localization_margin_m + self.control_tracking_margin_m

    def validate(self) -> None:
        if self.length_m <= 0.0 or self.width_m <= 0.0 or self.wheelbase_m <= 0.0:
            raise ValueError("Vehicle dimensions and wheelbase must be positive")
        if self.front_overhang_m < 0.0 or self.rear_overhang_m < 0.0:
            raise ValueError("Vehicle overhangs must be non-negative")
        computed_len = self.rear_overhang_m + self.wheelbase_m + self.front_overhang_m
        if abs(computed_len - self.length_m) > 1e-3:
            raise ValueError(
                f"rear_overhang + wheelbase + front_overhang ({computed_len:.3f}) != length_m ({self.length_m:.3f})"
            )
        if not (0.0 < self.max_steer_angle_rad < 1.2):
            raise ValueError("max_steer_angle_rad must lie in (0, 1.2)")
        if self.localization_margin_m < 0.0 or self.control_tracking_margin_m < 0.0:
            raise ValueError("Safety margins must be non-negative")


@dataclass(frozen=True)
class EgoPose:
    """Single-rigid-body ego vehicle pose & motion state at a timestamp."""

    timestamp: float
    x: float              # rear-axle center x in map frame [m]
    y: float              # rear-axle center y in map frame [m]
    psi: float            # vehicle heading [rad]
    v_mps: float          # longitudinal speed [m/s]
    delta_rad: float = 0.0
    yaw_rate: float = 0.0
    ax_mps2: float = 0.0
    ay_mps2: float = 0.0


def compute_ego_polygon(
    pose: EgoPose,
    geom: EgoGeometryConfig,
    include_margins: bool = True,
) -> np.ndarray:
    """Compute exact 2D CCW bounding polygon ``(4, 2)`` of the passenger car."""
    m = geom.total_margin_m if include_margins else 0.0
    x_min = -geom.rear_overhang_m - m
    x_max = geom.wheelbase_m + geom.front_overhang_m + m
    hw = 0.5 * geom.width_m + m

    local = np.array(
        [[x_min, -hw], [x_max, -hw], [x_max, hw], [x_min, hw]],
        dtype=np.float64,
    )
    c = math.cos(pose.psi)
    s = math.sin(pose.psi)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return (local @ rot.T) + np.array([pose.x, pose.y], dtype=np.float64)
