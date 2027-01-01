"""Unit & integration tests for Layer 3 (Dynamic MINCO, OT-MPC, GaeaRT Safety Manager, Golden Vectors)."""

from __future__ import annotations

import numpy as np
import pytest

from isa_mpc.eval.v1_0_scenario_regression import run_nine_scenario_regression
from isa_mpc.integration.golden_vectors import generate_golden_vectors
from isa_mpc.integration.minco_adapter import DynamicMINCOAdapter
from isa_mpc.integration.otmpc_adapter import OTMPCAdapter
from isa_mpc.integration.safety_manager import (
    GaeaRTSafetyManager,
    RuntimeMonitorConfig,
    SafetyAction,
)
from isa_mpc.interfaces.contracts import (
    BehaviorMode,
    ConfidenceSemantics,
    CoordinateFrame,
    PredictionSource,
    SafetyOccupancy,
)
from isa_mpc.occupancy.polygon_occupancy import oriented_box_polygon, polygon_min_distance
from isa_mpc.truck.articulated_model import DynamicArticulatedModel, DynamicTruckState
from isa_mpc.truck.geometry import TruckGeometryConfig


def _dummy_occ(agent_id: str, x_start: float, y_pos: float, valid_until: float = 1.0, t_len: int = 10) -> SafetyOccupancy:
    tgrid = np.arange(t_len, dtype=np.float64) * 0.32
    polys = tuple(
        oriented_box_polygon(x_start + 10.0 * k * 0.32, y_pos, 0.0, 5.0, 2.2)
        for k in range(t_len)
    )
    return SafetyOccupancy(
        agent_id=agent_id,
        timestamp=0.0,
        valid_until_timestamp=valid_until,
        time_grid=tgrid,
        coordinate_frame=CoordinateFrame.MAP_ENU,
        mode_id=BehaviorMode.LANE_KEEPING,
        mode_probability=1.0,
        prediction_source=PredictionSource.BAYESIAN_IMM,
        occupancy_polygons=polys,
        uncertainty_margin_m={"prediction": 0.2, "localization": 0.15, "model": 0.1},
        confidence_semantics=ConfidenceSemantics.ROBUST_BOUND,
        validity=True,
    )


def test_broadphase_aabb_distance_exact_parity() -> None:
    """Broad-phase AABB pruning must NEVER alter exact distance when within upper_bound_m."""
    rng = np.random.default_rng(123)
    for _ in range(50):
        pa = oriented_box_polygon(float(rng.uniform(-10, 10)), float(rng.uniform(-10, 10)), float(rng.uniform(-3, 3)), 7.5, 2.55)
        pb = oriented_box_polygon(float(rng.uniform(-10, 10)), float(rng.uniform(-10, 10)), float(rng.uniform(-3, 3)), 4.5, 1.9)
        d_exact = polygon_min_distance(pa, pb)
        d_pruned = polygon_min_distance(pa, pb, upper_bound_m=3.0)
        if d_exact <= 3.0:
            assert abs(d_exact - d_pruned) < 1e-10
        else:
            assert d_pruned > 3.0


def test_minco_adapter_halfplanes_and_fail_closed_expiry() -> None:
    geom = TruckGeometryConfig()
    dyn = DynamicArticulatedModel(geom=geom)
    s0 = DynamicTruckState(0.0, 0.0, 1.875, 0.0, 0.0, 18.0, 0.0, 0.0, 0.0, 0.0)
    poses = [s.to_articulated_pose() for s in dyn.rollout(s0, [0.0] * 9, [0.0] * 9, 0.32, 0.85)]

    occ_ahead = _dummy_occ("SV_AHEAD", x_start=20.0, y_pos=1.875, valid_until=1.0, t_len=10)
    adapter = DynamicMINCOAdapter(geom=geom)
    bundle = adapter.build_constraints(poses, [occ_ahead], now=0.2)
    assert len(bundle.halfplane_constraints) > 0
    # Ahead vehicle in same lane must tighten longitudinal speed cap below cruise ceiling
    assert float(np.min(bundle.max_speed_profile_mps)) < 18.0

    # Expired occupancy MUST fail closed
    occ_stale = _dummy_occ("SV_STALE", x_start=20.0, y_pos=1.875, valid_until=0.1, t_len=10)
    with pytest.raises(ValueError, match="expired"):
        adapter.build_constraints(poses, [occ_stale], now=0.5)


def test_otmpc_and_safety_manager_all_four_actions() -> None:
    geom = TruckGeometryConfig()
    dyn = DynamicArticulatedModel(geom=geom)
    otmpc = OTMPCAdapter(geom=geom, dyn_model=dyn)
    sm = GaeaRTSafetyManager(geom=geom, dyn_model=dyn, monitor_config=RuntimeMonitorConfig(deadline_ms=100.0))

    s0 = DynamicTruckState(0.0, 0.0, 1.875, 0.0, 0.0, 18.0, 0.0, 0.0, 0.0, 0.0)
    poses = [s.to_articulated_pose() for s in dyn.rollout(s0, [0.0] * 9, [0.0] * 9, 0.32, 0.85)]

    # 1. EXECUTE_NOMINAL on clear road
    res_clear = otmpc.optimize_or_refine(s0, poses, [0.0] * 9, [], now=0.0, mu_friction=0.85)
    arb_nom = sm.arbitrate(s0, res_clear, [], [], now=0.0, elapsed_ms=10.0, dt=0.32, horizon_steps=9)
    assert arb_nom.action == SafetyAction.EXECUTE_NOMINAL
    assert not arb_nom.mrm_triggered

    # 2. TRIGGER_MRM_DECEL_IN_LANE on deadline overrun (>100 ms)
    arb_to = sm.arbitrate(s0, res_clear, [], [], now=0.0, elapsed_ms=140.0, dt=0.32, horizon_steps=9)
    assert arb_to.action == SafetyAction.TRIGGER_MRM_DECEL_IN_LANE
    assert arb_to.mrm_triggered
    assert arb_to.health_report.deadline_exceeded

    # 3. EXECUTE_OTMPC_CORRECTED when moderate braking clears slower vehicle ahead
    occ_slow = _dummy_occ("SV_SLOW", x_start=25.0, y_pos=1.875, valid_until=1.0, t_len=10)
    res_ref = otmpc.optimize_or_refine(s0, poses, [0.0] * 9, [occ_slow], now=0.0, mu_friction=0.85)
    arb_ref = sm.arbitrate(s0, res_ref, [], [occ_slow], now=0.0, elapsed_ms=15.0, dt=0.32, horizon_steps=9)
    assert arb_ref.action == SafetyAction.EXECUTE_OTMPC_CORRECTED
    assert not arb_ref.mrm_triggered
    assert res_ref.applied_decel_mps2 < 0.0

    # 4. TRIGGER_MRM_EMERGENCY_STOP when unavoidable imminent collision sits right in front
    occ_imminent = _dummy_occ("SV_BLOCK", x_start=9.0, y_pos=1.875, valid_until=1.0, t_len=10)
    res_blk = otmpc.optimize_or_refine(s0, poses, [0.0] * 9, [occ_imminent], now=0.0, mu_friction=0.85)
    arb_em = sm.arbitrate(s0, res_blk, [], [occ_imminent], now=0.0, elapsed_ms=15.0, dt=0.32, horizon_steps=9)
    assert arb_em.action == SafetyAction.TRIGGER_MRM_EMERGENCY_STOP
    assert arb_em.mrm_triggered


def test_nine_scenario_system_regression_all_pass() -> None:
    report = run_nine_scenario_regression()
    assert report["all_nine_passed"], f"Failed scenarios: {[s for s in report['scenarios'] if not s['passed']]}"
    assert report["passed_count"] == 9
    # Broad-phase AABB + SAT optimization should significantly speed up N=10 evaluation (< 250 ms in Python)
    assert report["broadphase_optimized_layer2_scaling_ms"]["N=10"]["safety_eval_ms"] < 250.0


def test_golden_vectors_deterministic() -> None:
    v1 = generate_golden_vectors()
    v2 = generate_golden_vectors()
    assert v1 == v2
    assert v1["layer3_safety_arbitration"]["action"] == "execute_nominal"
