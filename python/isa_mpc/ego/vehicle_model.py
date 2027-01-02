"""Two-tier passenger car motion models (0–120 km/h).

- Tier 1: ``KinematicBicycleModel`` — RK4 rear-axle kinematic bicycle model for
  urban turning geometry, corridor width, and low-to-medium speed maneuvers.
- Tier 2: ``DynamicBicycleModel`` — nonlinear friction-saturated 2-DOF lateral/yaw
  bicycle dynamics (1850 kg reference passenger car) for highway stability,
  lateral acceleration limits, sideslip limits, and road-friction-bounded braking.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from isa_mpc.ego.geometry import EgoGeometryConfig, EgoPose, wrap_angle

_GRAVITY = 9.80665


@dataclass(frozen=True)
class EgoDynamicsConfig:
    """Dynamic parameters for a 1850 kg L4 passenger car (0–120 km/h)."""

    mass_kg: float = 1850.0
    iz_kgm2: float = 3200.0

    # CG offsets along longitudinal axis (lf + lr = wheelbase 2.85 m)
    lf_m: float = 1.35  # CG to front axle
    lr_m: float = 1.50  # CG to rear axle

    # Axle cornering stiffnesses [N/rad]
    c_alpha_front: float = 95_000.0
    c_alpha_rear: float = 105_000.0

    # Steering & braking actuator dynamics
    steer_time_constant_s: float = 0.08
    max_steer_rate_radps: float = 0.60
    brake_reaction_time_s: float = 0.15
    max_service_decel_mps2: float = 8.0
    max_accel_mps2: float = 3.5

    # Operational safety envelopes (0–120 km/h)
    max_speed_mps: float = 33.33        # 120 km/h
    max_highway_ay_ratio_mu: float = 0.65  # comfort & stability lateral limit = 0.65 * mu * g
    max_yaw_rate_radps: float = 0.85
    max_sideslip_rad: float = 0.18      # ~10.3 deg sideslip stability limit

    calibration_source: str = "passenger_car_reference_config"

    @property
    def fz_front_n(self) -> float:
        return self.mass_kg * _GRAVITY * (self.lr_m / (self.lf_m + self.lr_m))

    @property
    def fz_rear_n(self) -> float:
        return self.mass_kg * _GRAVITY * (self.lf_m / (self.lf_m + self.lr_m))

    def validate(self) -> None:
        if self.mass_kg <= 0.0 or self.iz_kgm2 <= 0.0:
            raise ValueError("mass_kg and iz_kgm2 must be positive")
        if self.lf_m <= 0.0 or self.lr_m <= 0.0:
            raise ValueError("lf_m and lr_m must be positive")
        if self.c_alpha_front <= 0.0 or self.c_alpha_rear <= 0.0:
            raise ValueError("Cornering stiffnesses must be positive")
        if self.max_service_decel_mps2 <= 0.0 or self.steer_time_constant_s <= 0.0:
            raise ValueError("Actuator limits must be positive")


@dataclass(frozen=True)
class DynamicEgoState:
    """Full dynamic state of the passenger car (x, y at rear-axle center; vy at CG)."""

    timestamp: float
    x: float
    y: float
    psi: float
    vx: float
    vy: float
    r: float
    delta: float
    ax: float = 0.0
    ay: float = 0.0

    def to_ego_pose(self) -> EgoPose:
        return EgoPose(
            timestamp=self.timestamp,
            x=self.x,
            y=self.y,
            psi=self.psi,
            v_mps=self.vx,
            delta_rad=self.delta,
            yaw_rate=self.r,
            ax_mps2=self.ax,
            ay_mps2=self.ay,
        )


@dataclass(frozen=True)
class DynamicFeasibilityReport:
    feasible: bool
    mu_friction: float
    max_abs_ay_mps2: float
    ay_limit_mps2: float
    max_abs_yaw_rate_radps: float
    max_abs_sideslip_rad: float
    stability_risk: bool
    max_available_decel_mps2: float
    min_stopping_distance_m: float
    violations: tuple[str, ...]


class KinematicBicycleModel:
    """Tier 1: Exact RK4 front-wheel-steered kinematic bicycle model."""

    def __init__(self, geom: EgoGeometryConfig = EgoGeometryConfig()) -> None:
        geom.validate()
        self.geom = geom

    def _rhs(self, state: np.ndarray, v: float, delta: float) -> np.ndarray:
        _, _, psi = state
        delta_c = float(np.clip(delta, -self.geom.max_steer_angle_rad, self.geom.max_steer_angle_rad))
        psi_dot = (v / self.geom.wheelbase_m) * math.tan(delta_c)
        return np.array([v * math.cos(psi), v * math.sin(psi), psi_dot], dtype=np.float64)

    def step(self, pose: EgoPose, v_mps: float, delta_rad: float, dt: float) -> EgoPose:
        y = np.array([pose.x, pose.y, pose.psi], dtype=np.float64)
        k1 = self._rhs(y, v_mps, delta_rad)
        k2 = self._rhs(y + 0.5 * dt * k1, v_mps, delta_rad)
        k3 = self._rhs(y + 0.5 * dt * k2, v_mps, delta_rad)
        k4 = self._rhs(y + dt * k3, v_mps, delta_rad)
        y_next = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        delta_c = float(np.clip(delta_rad, -self.geom.max_steer_angle_rad, self.geom.max_steer_angle_rad))
        r = float(k1[2])
        ax = (v_mps - pose.v_mps) / max(dt, 1e-6)
        return EgoPose(
            timestamp=round(pose.timestamp + dt, 6),
            x=float(y_next[0]),
            y=float(y_next[1]),
            psi=wrap_angle(float(y_next[2])),
            v_mps=float(v_mps),
            delta_rad=delta_c,
            yaw_rate=r,
            ax_mps2=float(ax),
            ay_mps2=float(v_mps * r),
        )

    def rollout(
        self,
        initial_pose: EgoPose,
        speeds_mps: Sequence[float],
        steers_rad: Sequence[float],
        dt: float,
    ) -> list[EgoPose]:
        if len(speeds_mps) != len(steers_rad):
            raise ValueError("speeds_mps and steers_rad must have equal length")
        poses = [initial_pose]
        cur = initial_pose
        for v, delta in zip(speeds_mps, steers_rad):
            cur = self.step(cur, float(v), float(delta), dt)
            poses.append(cur)
        return poses


class DynamicBicycleModel:
    """Tier 2: 0–120 km/h passenger car lateral/yaw dynamic bicycle model with tire saturation."""

    def __init__(
        self,
        geom: EgoGeometryConfig = EgoGeometryConfig(),
        dyn: EgoDynamicsConfig = EgoDynamicsConfig(),
    ) -> None:
        geom.validate()
        dyn.validate()
        self.geom = geom
        self.dyn = dyn

    @staticmethod
    def _saturated_tire_force(alpha: float, c_alpha: float, fz: float, mu: float) -> float:
        """Smooth friction-bounded lateral tire force F_y = -mu*Fz*tanh(C*alpha/(mu*Fz))."""
        f_max = max(mu * fz, 1.0)
        return -f_max * math.tanh((c_alpha * alpha) / f_max)

    def _compute_accelerations(
        self,
        vx: float,
        vy: float,
        r: float,
        delta: float,
        ax_cmd: float,
        mu: float,
    ) -> tuple[float, float, float, float]:
        d = self.dyn
        a_brake_max = min(d.max_service_decel_mps2, 0.90 * max(mu, 0.05) * _GRAVITY)
        ax_actual = float(np.clip(ax_cmd, -a_brake_max, d.max_accel_mps2))

        # Low-speed kinematic blend below 2.0 m/s to prevent tire-slip stiffness singularity
        if abs(vx) < 2.0:
            r_kin = (vx / self.geom.wheelbase_m) * math.tan(delta)
            r_dot = (r_kin - r) / 0.05
            vy_dot = -vy / 0.05
            ay = vx * r_kin
            return ax_actual, vy_dot, r_dot, float(ay)

        vx_safe = max(abs(vx), 2.0)
        alpha_f = math.atan2(vy + d.lf_m * r, vx_safe) - delta
        alpha_r = math.atan2(vy - d.lr_m * r, vx_safe)

        fy_f = self._saturated_tire_force(alpha_f, d.c_alpha_front, d.fz_front_n, mu)
        fy_r = self._saturated_tire_force(alpha_r, d.c_alpha_rear, d.fz_rear_n, mu)

        vy_dot = (fy_f * math.cos(delta) + fy_r) / d.mass_kg - vx_safe * r
        r_dot = (d.lf_m * fy_f * math.cos(delta) - d.lr_m * fy_r) / d.iz_kgm2
        ay = vy_dot + vx_safe * r
        return ax_actual, float(vy_dot), float(r_dot), float(ay)

    def step(
        self,
        state: DynamicEgoState,
        ax_cmd: float,
        delta_cmd: float,
        dt: float,
        mu_friction: float = 0.85,
        substeps: int = 8,
    ) -> DynamicEgoState:
        """Integrate 2-DOF dynamic bicycle model over ``dt`` using sub-stepped RK2."""
        sub_dt = dt / max(substeps, 1)
        x, y, psi = state.x, state.y, state.psi
        vx, vy, r = state.vx, state.vy, state.r
        delta = state.delta
        ax_last, ay_last = state.ax, state.ay

        delta_tgt = float(np.clip(delta_cmd, -self.geom.max_steer_angle_rad, self.geom.max_steer_angle_rad))
        lr = self.dyn.lr_m

        for _ in range(max(substeps, 1)):
            delta_dot = (delta_tgt - delta) / self.dyn.steer_time_constant_s
            delta_dot = float(np.clip(delta_dot, -self.dyn.max_steer_rate_radps, self.dyn.max_steer_rate_radps))

            ax_a, vy_dot, r_dot, ay_a = self._compute_accelerations(vx, vy, r, delta, ax_cmd, mu_friction)

            vx_m = max(0.0, vx + 0.5 * sub_dt * ax_a)
            vy_m = vy + 0.5 * sub_dt * vy_dot
            r_m = r + 0.5 * sub_dt * r_dot
            psi_m = wrap_angle(psi + 0.5 * sub_dt * r)
            delta_m = delta + 0.5 * sub_dt * delta_dot

            ax_m, vy_dot_m, r_dot_m, ay_m = self._compute_accelerations(vx_m, vy_m, r_m, delta_m, ax_cmd, mu_friction)

            # Rear-axle lateral velocity = vy_cg - lr * r
            vy_rear = vy_m - lr * r_m
            c_m = math.cos(psi_m)
            s_m = math.sin(psi_m)
            x += sub_dt * (vx_m * c_m - vy_rear * s_m)
            y += sub_dt * (vx_m * s_m + vy_rear * c_m)
            psi = wrap_angle(psi + sub_dt * r_m)
            vx = max(0.0, vx + sub_dt * ax_m)
            vy = vy + sub_dt * vy_dot_m
            r = r + sub_dt * r_dot_m
            delta = float(
                np.clip(delta + sub_dt * delta_dot, -self.geom.max_steer_angle_rad, self.geom.max_steer_angle_rad)
            )
            ax_last, ay_last = ax_m, ay_m

        return DynamicEgoState(
            timestamp=round(state.timestamp + dt, 6),
            x=float(x),
            y=float(y),
            psi=psi,
            vx=float(vx),
            vy=float(vy),
            r=float(r),
            delta=float(delta),
            ax=float(ax_last),
            ay=float(ay_last),
        )

    def rollout(
        self,
        initial_state: DynamicEgoState,
        ax_cmds: Sequence[float],
        delta_cmds: Sequence[float],
        dt: float,
        mu_friction: float = 0.85,
    ) -> list[DynamicEgoState]:
        if len(ax_cmds) != len(delta_cmds):
            raise ValueError("ax_cmds and delta_cmds must have equal length")
        states = [initial_state]
        cur = initial_state
        for ax_c, d_c in zip(ax_cmds, delta_cmds):
            cur = self.step(cur, float(ax_c), float(d_c), dt, mu_friction=mu_friction)
            states.append(cur)
        return states

    def min_stopping_distance(self, v_mps: float, mu_friction: float = 0.85) -> tuple[float, float]:
        """Return ``(a_brake_max_mps2, min_stopping_distance_m)`` including actuator lag."""
        v = max(float(v_mps), 0.0)
        a_max = min(self.dyn.max_service_decel_mps2, 0.90 * max(mu_friction, 0.05) * _GRAVITY)
        d_stop = v * self.dyn.brake_reaction_time_s + (v * v) / (2.0 * a_max)
        return float(a_max), float(d_stop)

    def check_dynamic_feasibility(
        self,
        trajectory: Sequence[EgoPose],
        mu_friction: float = 0.85,
        sideslip_rad: Sequence[float] | None = None,
    ) -> DynamicFeasibilityReport:
        """Certify a passenger car trajectory against lateral, yaw, speed, and stability limits."""
        if not trajectory:
            raise ValueError("trajectory must be non-empty")

        max_v = max(abs(p.v_mps) for p in trajectory)
        max_ay = max(abs(p.ay_mps2) for p in trajectory)
        max_r = max(abs(p.yaw_rate) for p in trajectory)
        max_beta = (
            max((abs(float(b)) for b in sideslip_rad), default=0.0)
            if sideslip_rad is not None
            else 0.0
        )

        ay_lim = self.dyn.max_highway_ay_ratio_mu * max(mu_friction, 0.05) * _GRAVITY
        a_brake_max, d_stop = self.min_stopping_distance(trajectory[0].v_mps, mu_friction=mu_friction)

        violations: list[str] = []
        stability_risk = False
        if max_v > self.dyn.max_speed_mps + 1e-3:
            violations.append(f"speed_exceeded:{max_v:.2f}>{self.dyn.max_speed_mps:.2f}m/s")
        if max_ay > ay_lim:
            violations.append(f"ego_ay_exceeded:{max_ay:.2f}>{ay_lim:.2f}m/s^2(mu={mu_friction:.2f})")
            stability_risk = True
        if max_r > self.dyn.max_yaw_rate_radps:
            violations.append(f"yaw_rate_exceeded:{max_r:.3f}>{self.dyn.max_yaw_rate_radps:.3f}rad/s")
            stability_risk = True
        if max_beta > self.dyn.max_sideslip_rad:
            violations.append(f"sideslip_exceeded:{max_beta:.3f}>{self.dyn.max_sideslip_rad:.3f}rad")
            stability_risk = True

        return DynamicFeasibilityReport(
            feasible=len(violations) == 0,
            mu_friction=float(mu_friction),
            max_abs_ay_mps2=round(max_ay, 4),
            ay_limit_mps2=round(ay_lim, 4),
            max_abs_yaw_rate_radps=round(max_r, 4),
            max_abs_sideslip_rad=round(max_beta, 5),
            stability_risk=stability_risk,
            max_available_decel_mps2=round(a_brake_max, 4),
            min_stopping_distance_m=round(d_stop, 3),
            violations=tuple(violations),
        )
