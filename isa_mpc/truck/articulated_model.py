"""Two-tier single-articulated 49 t semi-truck models (Kinematic + 60–80 km/h Dynamic).

Tier 1 (``KinematicArticulatedModel``):
    Exact single-articulated kinematics with RK4 integration. Suitable for low-speed
    intersection turning geometry, off-tracking, tail swing-out, and initialization.
    Per roadmap §10.2, MUST NOT be used alone to certify 60–80 km/h dynamic stability.

Tier 2 (``DynamicArticulatedModel``):
    49 t gross mass tractor-trailer yaw/lateral dynamics with friction-saturated
    tire cornering forces (front, drive, trailer axle groups), fifth-wheel hitch
    coupling, steering actuator first-order lag, and dynamic feasibility certification
    (articulation limit, lateral acceleration vs mu*g, yaw rate, jackknife margin,
    and friction-limited braking feasibility).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from isa_mpc.truck.geometry import ArticulatedPose, TruckGeometryConfig, wrap_angle


_GRAVITY = 9.81


@dataclass(frozen=True)
class TruckDynamicsConfig:
    calibration_source: str = "engineering_reference_pending_oem"

    # Mass & yaw inertia split (total GCW = 49,000 kg)
    m_tractor_kg: float = 10_000.0
    m_trailer_kg: float = 39_000.0
    iz_tractor_kgm2: float = 32_000.0
    iz_trailer_kgm2: float = 420_000.0

    # CG offsets [m]
    a_front_to_cg1_m: float = 1.80     # tractor front axle to tractor CG
    b_cg1_to_rear_m: float = 2.40      # tractor CG to tractor rear drive-axle center (a+b = L1 = 4.2 m)
    hitch_behind_cg1_m: float = 2.05   # tractor CG to fifth-wheel hitch (= b - hitch_offset_x)
    d_hitch_to_cg2_m: float = 4.80     # kingpin to trailer CG
    e_cg2_to_axle_m: float = 3.40      # trailer CG to trailer axle-group center (d+e = L2 = 8.2 m)

    # Axle-group vertical loads [N] (sum ≈ 49,000 * 9.81 = 480,690 N)
    fz_front_n: float = 68_000.0
    fz_drive_n: float = 176_000.0
    fz_trailer_n: float = 236_690.0

    # Linear cornering stiffness per axle group [N/rad]
    c_alpha_front: float = 320_000.0
    c_alpha_drive: float = 680_000.0
    c_alpha_trailer: float = 820_000.0

    # Steering actuator lag & braking/lateral safety bounds
    steer_time_constant_s: float = 0.18
    max_steer_rate_radps: float = 0.45
    max_service_decel_mps2: float = 5.5      # dry asphalt service brake ceiling (49 t heavy truck)
    max_highway_ay_ratio_mu: float = 0.45    # rollover-aware lateral accel limit <= 0.45 * mu * g
    max_yaw_rate_radps: float = 0.65
    max_highway_articulation_rad: float = 0.52  # ~30 deg at >= 15 m/s (54+ km/h)
    brake_reaction_time_s: float = 0.35      # pneumatic brake build-up + system latency

    @property
    def total_mass_kg(self) -> float:
        return self.m_tractor_kg + self.m_trailer_kg

    def validate(self) -> None:
        if self.total_mass_kg <= 0.0 or self.iz_tractor_kgm2 <= 0.0 or self.iz_trailer_kgm2 <= 0.0:
            raise ValueError("Masses and inertias must be positive")
        if self.steer_time_constant_s <= 0.0 or self.max_service_decel_mps2 <= 0.0:
            raise ValueError("Actuator and braking bounds must be positive")


@dataclass(frozen=True)
class DynamicTruckState:
    timestamp: float
    x_tractor: float
    y_tractor: float
    psi_tractor: float
    psi_trailer: float
    vx: float
    vy_tractor: float
    r_tractor: float
    r_trailer: float
    delta: float
    ax: float = 0.0
    ay_tractor: float = 0.0
    ay_trailer: float = 0.0

    def to_articulated_pose(self) -> ArticulatedPose:
        return ArticulatedPose(
            timestamp=self.timestamp,
            x_tractor=self.x_tractor,
            y_tractor=self.y_tractor,
            psi_tractor=self.psi_tractor,
            psi_trailer=self.psi_trailer,
            v_mps=self.vx,
            delta_rad=self.delta,
            yaw_rate_tractor=self.r_tractor,
            yaw_rate_trailer=self.r_trailer,
            ax_mps2=self.ax,
            ay_tractor_mps2=self.ay_tractor,
            ay_trailer_mps2=self.ay_trailer,
        )


@dataclass(frozen=True)
class DynamicFeasibilityReport:
    feasible: bool
    mu_friction: float
    max_abs_articulation_rad: float
    articulation_limit_rad: float
    max_abs_ay_tractor_mps2: float
    max_abs_ay_trailer_mps2: float
    ay_limit_mps2: float
    max_abs_yaw_rate_radps: float
    jackknife_risk: bool
    max_available_decel_mps2: float
    min_stopping_distance_m: float
    violations: tuple[str, ...]


class KinematicArticulatedModel:
    """Tier 1: Exact RK4 single-articulated tractor-trailer kinematic model."""

    def __init__(self, geom: TruckGeometryConfig = TruckGeometryConfig()) -> None:
        geom.validate()
        self.geom = geom

    def _rhs(self, state: np.ndarray, v: float, delta: float) -> np.ndarray:
        _, _, psi1, psi2 = state
        l1 = self.geom.tractor_wheelbase_m
        l2 = self.geom.trailer_wheelbase_m
        lh = self.geom.hitch_offset_x_m
        delta_clamped = float(np.clip(delta, -self.geom.max_steer_angle_rad, self.geom.max_steer_angle_rad))

        gamma = wrap_angle(psi1 - psi2)
        psi1_dot = (v / l1) * math.tan(delta_clamped)
        psi2_dot = (v / l2) * math.sin(gamma) - (lh / l2) * psi1_dot * math.cos(gamma)
        return np.array(
            [v * math.cos(psi1), v * math.sin(psi1), psi1_dot, psi2_dot],
            dtype=np.float64,
        )

    def step(
        self,
        pose: ArticulatedPose,
        v_mps: float,
        delta_rad: float,
        dt: float,
    ) -> ArticulatedPose:
        y = np.array([pose.x_tractor, pose.y_tractor, pose.psi_tractor, pose.psi_trailer], dtype=np.float64)
        k1 = self._rhs(y, v_mps, delta_rad)
        k2 = self._rhs(y + 0.5 * dt * k1, v_mps, delta_rad)
        k3 = self._rhs(y + 0.5 * dt * k2, v_mps, delta_rad)
        k4 = self._rhs(y + dt * k3, v_mps, delta_rad)
        y_next = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        delta_c = float(np.clip(delta_rad, -self.geom.max_steer_angle_rad, self.geom.max_steer_angle_rad))
        r1 = float(k1[2])
        r2 = float(k1[3])
        ax = (v_mps - pose.v_mps) / max(dt, 1e-6)
        return ArticulatedPose(
            timestamp=round(pose.timestamp + dt, 6),
            x_tractor=float(y_next[0]),
            y_tractor=float(y_next[1]),
            psi_tractor=wrap_angle(float(y_next[2])),
            psi_trailer=wrap_angle(float(y_next[3])),
            v_mps=float(v_mps),
            delta_rad=delta_c,
            yaw_rate_tractor=r1,
            yaw_rate_trailer=r2,
            ax_mps2=float(ax),
            ay_tractor_mps2=float(v_mps * r1),
            ay_trailer_mps2=float(v_mps * r2),
        )

    def rollout(
        self,
        initial_pose: ArticulatedPose,
        speeds_mps: Sequence[float],
        steers_rad: Sequence[float],
        dt: float,
    ) -> list[ArticulatedPose]:
        if len(speeds_mps) != len(steers_rad):
            raise ValueError("speeds_mps and steers_rad must have equal length")
        poses = [initial_pose]
        cur = initial_pose
        for v, delta in zip(speeds_mps, steers_rad):
            cur = self.step(cur, float(v), float(delta), dt)
            poses.append(cur)
        return poses


class DynamicArticulatedModel:
    """Tier 2: 60–80 km/h 49 t tractor-trailer lateral/yaw dynamic model with tire saturation."""

    def __init__(
        self,
        geom: TruckGeometryConfig = TruckGeometryConfig(),
        dyn: TruckDynamicsConfig = TruckDynamicsConfig(),
    ) -> None:
        geom.validate()
        dyn.validate()
        self.geom = geom
        self.dyn = dyn

    @staticmethod
    def _saturated_tire_force(alpha: float, c_alpha: float, fz: float, mu: float) -> float:
        """Smooth friction-bounded tire lateral force F_y = -mu*Fz*tanh(C*alpha/(mu*Fz))."""
        f_max = max(mu * fz, 1.0)
        return -f_max * math.tanh((c_alpha * alpha) / f_max)

    def _compute_accelerations(
        self,
        vx: float,
        vy1: float,
        r1: float,
        gamma: float,
        gamma_dot: float,
        delta: float,
        ax_cmd: float,
        mu: float,
    ) -> tuple[float, float, float, float, float, float]:
        """Solve coupled 3-DOF lateral/yaw equations (vy1_dot, r1_dot, r2_dot) with hitch constraint."""
        d = self.dyn
        vx_safe = max(abs(vx), 1.5)
        r2 = r1 - gamma_dot

        # Tire slip angles
        alpha_f = math.atan2(vy1 + d.a_front_to_cg1_m * r1, vx_safe) - delta
        alpha_r = math.atan2(vy1 - d.b_cg1_to_rear_m * r1, vx_safe)
        # Trailer axle velocity in trailer body frame via hitch kinematic constraint
        vy_hitch_1 = vy1 - d.hitch_behind_cg1_m * r1
        vy_hitch_2 = vy_hitch_1 * math.cos(gamma) + vx_safe * math.sin(gamma)
        vx_hitch_2 = max(vx_safe * math.cos(gamma) - vy_hitch_1 * math.sin(gamma), 1.5)
        alpha_t = math.atan2(vy_hitch_2 - (d.d_hitch_to_cg2_m + d.e_cg2_to_axle_m) * r2, vx_hitch_2)

        # Tire lateral forces saturated by road friction mu
        fy_f = self._saturated_tire_force(alpha_f, d.c_alpha_front, d.fz_front_n, mu)
        fy_r = self._saturated_tire_force(alpha_r, d.c_alpha_drive, d.fz_drive_n, mu)
        fy_t = self._saturated_tire_force(alpha_t, d.c_alpha_trailer, d.fz_trailer_n, mu)

        # Friction-limited longitudinal acceleration (49 t service brake & road adhesion bound)
        a_brake_max = min(d.max_service_decel_mps2, 0.85 * mu * _GRAVITY)
        ax_actual = float(np.clip(ax_cmd, -a_brake_max, 1.5))

        # Exact coupled 3x3 Newton-Euler system for [vy1_dot, r1_dot, r2_dot]:
        # Hitch acceleration along trailer y-axis:
        #   a_{h,y}^{(2)} = cos(g)*(vy1_dot - h*r1_dot) + c_kin
        #   where c_kin = cos(g)*vx*r1 + sin(g)*(ax - vy1*r1 + h*r1^2)
        # Trailer CG lateral acceleration: a_y2 = cos(g)*(vy1_dot - h*r1_dot) - d2*r2_dot + c_kin
        # Hitch lateral force on trailer:  F_hy = m2*a_y2 - fy_t
        # Tractor lateral: m1*(vy1_dot + vx*r1) = fy_f + fy_r - cos(g)*F_hy
        # Tractor yaw:     iz1*r1_dot = a*fy_f - b*fy_r + h*cos(g)*F_hy
        # Trailer yaw:     iz2*r2_dot = d2*F_hy - e2*fy_t
        cg = math.cos(gamma)
        sg = math.sin(gamma)
        m1, m2 = d.m_tractor_kg, d.m_trailer_kg
        iz1, iz2 = d.iz_tractor_kgm2, d.iz_trailer_kgm2
        h = d.hitch_behind_cg1_m
        d2 = d.d_hitch_to_cg2_m
        e2 = d.e_cg2_to_axle_m

        c_kin = cg * vx_safe * r1 + sg * (ax_actual - vy1 * r1 + h * r1 * r1)

        # Analytic 3x3 solve for symmetric mass matrix (avoids np.linalg.solve overhead per substep)
        m00 = m1 + m2 * cg * cg + 1e-6
        m01 = -m2 * h * cg * cg
        m02 = -m2 * d2 * cg
        m11 = iz1 + m2 * h * h * cg * cg + 1e-6
        m12 = m2 * h * d2 * cg
        m22 = iz2 + m2 * d2 * d2 + 1e-6

        b0 = fy_f + fy_r + cg * fy_t - m1 * vx_safe * r1 - m2 * cg * c_kin
        b1 = d.a_front_to_cg1_m * fy_f - d.b_cg1_to_rear_m * fy_r - h * cg * fy_t + m2 * h * cg * c_kin
        b2 = -(d2 + e2) * fy_t + m2 * d2 * c_kin

        c00 = m11 * m22 - m12 * m12
        c01 = -(m01 * m22 - m12 * m02)
        c02 = m01 * m12 - m11 * m02
        c11 = m00 * m22 - m02 * m02
        c12 = -(m00 * m12 - m01 * m02)
        c22 = m00 * m11 - m01 * m01
        inv_det = 1.0 / (m00 * c00 + m01 * c01 + m02 * c02)

        vy1_dot = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det
        r1_dot = (c01 * b0 + c11 * b1 + c12 * b2) * inv_det
        r2_dot = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det

        ay1 = vy1_dot + vx_safe * r1
        ay2 = cg * (vy1_dot - h * r1_dot) - d2 * r2_dot + c_kin
        return ax_actual, vy1_dot, r1_dot, r2_dot, float(ay1), float(ay2)

    def step(
        self,
        state: DynamicTruckState,
        ax_cmd: float,
        delta_cmd: float,
        dt: float,
        mu_friction: float = 0.85,
        substeps: int = 8,
    ) -> DynamicTruckState:
        """Integrate 49 t dynamic articulated model over ``dt`` using sub-stepped RK2."""
        sub_dt = dt / max(substeps, 1)
        x1, y1 = state.x_tractor, state.y_tractor
        psi1, psi2 = state.psi_tractor, state.psi_trailer
        vx, vy1 = state.vx, state.vy_tractor
        r1, r2 = state.r_tractor, state.r_trailer
        delta = state.delta
        ax_last, ay1_last, ay2_last = state.ax, state.ay_tractor, state.ay_trailer

        delta_tgt = float(np.clip(delta_cmd, -self.geom.max_steer_angle_rad, self.geom.max_steer_angle_rad))

        for _ in range(max(substeps, 1)):
            # First-order steering actuator with rate limit
            delta_dot = (delta_tgt - delta) / self.dyn.steer_time_constant_s
            delta_dot = float(np.clip(delta_dot, -self.dyn.max_steer_rate_radps, self.dyn.max_steer_rate_radps))

            gamma = wrap_angle(psi1 - psi2)
            gamma_dot = r1 - r2
            ax_a, vy1_dot, r1_dot, r2_dot, ay1, ay2 = self._compute_accelerations(
                vx, vy1, r1, gamma, gamma_dot, delta, ax_cmd, mu_friction
            )

            # Midpoint (RK2) step for numerical stability at 60-80 km/h
            vx_m = max(0.0, vx + 0.5 * sub_dt * ax_a)
            vy1_m = vy1 + 0.5 * sub_dt * vy1_dot
            r1_m = r1 + 0.5 * sub_dt * r1_dot
            r2_m = r2 + 0.5 * sub_dt * r2_dot
            psi1_m = wrap_angle(psi1 + 0.5 * sub_dt * r1)
            psi2_m = wrap_angle(psi2 + 0.5 * sub_dt * r2)
            delta_m = delta + 0.5 * sub_dt * delta_dot

            gamma_m = wrap_angle(psi1_m - psi2_m)
            ax_m, vy1_dot_m, r1_dot_m, r2_dot_m, ay1_m, ay2_m = self._compute_accelerations(
                vx_m, vy1_m, r1_m, gamma_m, r1_m - r2_m, delta_m, ax_cmd, mu_friction
            )

            # World velocity at tractor rear drive-axle reference point
            vy_rear = vy1_m - self.dyn.b_cg1_to_rear_m * r1_m
            x1 += sub_dt * (vx_m * math.cos(psi1_m) - vy_rear * math.sin(psi1_m))
            y1 += sub_dt * (vx_m * math.sin(psi1_m) + vy_rear * math.cos(psi1_m))
            psi1 = wrap_angle(psi1 + sub_dt * r1_m)
            psi2 = wrap_angle(psi2 + sub_dt * r2_m)
            vx = max(0.0, vx + sub_dt * ax_m)
            vy1 = vy1 + sub_dt * vy1_dot_m
            r1 = r1 + sub_dt * r1_dot_m
            r2 = r2 + sub_dt * r2_dot_m
            delta = float(np.clip(delta + sub_dt * delta_dot, -self.geom.max_steer_angle_rad, self.geom.max_steer_angle_rad))
            ax_last, ay1_last, ay2_last = ax_m, ay1_m, ay2_m

        return DynamicTruckState(
            timestamp=round(state.timestamp + dt, 6),
            x_tractor=float(x1),
            y_tractor=float(y1),
            psi_tractor=psi1,
            psi_trailer=psi2,
            vx=float(vx),
            vy_tractor=float(vy1),
            r_tractor=float(r1),
            r_trailer=float(r2),
            delta=float(delta),
            ax=float(ax_last),
            ay_tractor=float(ay1_last),
            ay_trailer=float(ay2_last),
        )

    def rollout(
        self,
        initial_state: DynamicTruckState,
        ax_cmds: Sequence[float],
        delta_cmds: Sequence[float],
        dt: float,
        mu_friction: float = 0.85,
    ) -> list[DynamicTruckState]:
        if len(ax_cmds) != len(delta_cmds):
            raise ValueError("ax_cmds and delta_cmds must have equal length")
        states = [initial_state]
        cur = initial_state
        for ax_c, d_c in zip(ax_cmds, delta_cmds):
            cur = self.step(cur, float(ax_c), float(d_c), dt, mu_friction=mu_friction)
            states.append(cur)
        return states

    def min_stopping_distance(self, v_mps: float, mu_friction: float = 0.85) -> tuple[float, float]:
        """Return ``(a_brake_max_mps2, min_stopping_distance_m)`` including pneumatic brake lag."""
        v = max(float(v_mps), 0.0)
        a_max = min(self.dyn.max_service_decel_mps2, 0.85 * max(mu_friction, 0.05) * _GRAVITY)
        d_stop = v * self.dyn.brake_reaction_time_s + (v * v) / (2.0 * a_max)
        return float(a_max), float(d_stop)

    def check_dynamic_feasibility(
        self,
        trajectory: Sequence[ArticulatedPose],
        mu_friction: float = 0.85,
    ) -> DynamicFeasibilityReport:
        """Certify a 49 t articulated trajectory against dynamic & stability limits."""
        if not trajectory:
            raise ValueError("trajectory must be non-empty")

        max_v = max(abs(p.v_mps) for p in trajectory)
        max_gamma = max(abs(p.articulation_angle_rad) for p in trajectory)
        max_ay1 = max(abs(p.ay_tractor_mps2) for p in trajectory)
        max_ay2 = max(abs(p.ay_trailer_mps2) for p in trajectory)
        max_r = max(max(abs(p.yaw_rate_tractor), abs(p.yaw_rate_trailer)) for p in trajectory)

        # Speed-dependent articulation limit: tight at highway speeds (>= 15 m/s ≈ 54 km/h)
        gamma_lim = (
            self.dyn.max_highway_articulation_rad
            if max_v >= 15.0
            else self.geom.max_articulation_angle_rad
        )
        ay_lim = self.dyn.max_highway_ay_ratio_mu * max(mu_friction, 0.05) * _GRAVITY
        a_brake_max, d_stop = self.min_stopping_distance(trajectory[0].v_mps, mu_friction=mu_friction)

        violations: list[str] = []
        jackknife = False
        if max_gamma > gamma_lim:
            violations.append(f"articulation_exceeded:{max_gamma:.3f}>{gamma_lim:.3f}rad")
            if max_v >= 15.0:
                jackknife = True
        if max_ay1 > ay_lim:
            violations.append(f"tractor_ay_exceeded:{max_ay1:.2f}>{ay_lim:.2f}m/s^2(mu={mu_friction:.2f})")
        if max_ay2 > ay_lim:
            violations.append(f"trailer_ay_exceeded:{max_ay2:.2f}>{ay_lim:.2f}m/s^2(mu={mu_friction:.2f})")
        if max_r > self.dyn.max_yaw_rate_radps:
            violations.append(f"yaw_rate_exceeded:{max_r:.3f}>{self.dyn.max_yaw_rate_radps:.3f}rad/s")

        # Check rapid articulation growth under high speed (jackknife onset)
        if len(trajectory) >= 2 and max_v >= 15.0:
            for prev, nxt in zip(trajectory[:-1], trajectory[1:]):
                dt_step = max(nxt.timestamp - prev.timestamp, 1e-3)
                g_rate = abs(wrap_angle(nxt.articulation_angle_rad - prev.articulation_angle_rad)) / dt_step
                if g_rate > 0.65:
                    jackknife = True
                    violations.append(f"jackknife_rate_exceeded:{g_rate:.2f}rad/s")
                    break

        return DynamicFeasibilityReport(
            feasible=len(violations) == 0,
            mu_friction=float(mu_friction),
            max_abs_articulation_rad=round(max_gamma, 5),
            articulation_limit_rad=round(gamma_lim, 5),
            max_abs_ay_tractor_mps2=round(max_ay1, 4),
            max_abs_ay_trailer_mps2=round(max_ay2, 4),
            ay_limit_mps2=round(ay_lim, 4),
            max_abs_yaw_rate_radps=round(max_r, 4),
            jackknife_risk=jackknife,
            max_available_decel_mps2=round(a_brake_max, 4),
            min_stopping_distance_m=round(d_stop, 3),
            violations=tuple(violations),
        )
