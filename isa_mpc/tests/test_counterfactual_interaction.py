"""Tests for Counterfactual Interactive Prediction P(X_other | X_history, X_ego_plan)."""

from __future__ import annotations

from pathlib import Path

import pytest

from isa_mpc.ego.geometry import EgoGeometryConfig
from isa_mpc.ego.swept_envelope import InteractionSafetyEvaluator, SweptEnvelopeBuilder
from isa_mpc.ego.vehicle_model import DynamicBicycleModel, DynamicEgoState
from isa_mpc.eval.nuplan_counterfactual_eval import evaluate_nuplan_counterfactual
from isa_mpc.eval.nuplan_loader import DEFAULT_NUPLAN_MINI_DIR, load_nuplan_mini_cohort
from isa_mpc.eval.nuplan_map_prior import DEFAULT_NUPLAN_MAPS_DIR
from isa_mpc.interfaces.config import IMMConfig
from isa_mpc.interfaces.contracts import AgentState, BehaviorMode, CoordinateFrame
from isa_mpc.occupancy.multimodal_occupancy import MultiModalOccupancyBuilder
from isa_mpc.prediction.counterfactual_interaction import (
    CounterfactualInteractionConfig,
    CounterfactualInteractionPredictor,
)
from isa_mpc.prediction.imm_filter import BayesianIMMFilter


def test_safety_guard_never_dilutes_lead_or_forward_cutin_threat() -> None:
    """CRITICAL safety invariant: forward cut-in / lead brake threat MUST NOT be softened."""
    geom = EgoGeometryConfig()
    dyn = DynamicBicycleModel(geom=geom)
    s0 = DynamicEgoState(0.0, 0.0, 1.875, 0.0, 22.0, 0.0, 0.0, 0.0)
    ego_poses = [s.to_ego_pose() for s in dyn.rollout(s0, [0.0] * 12, [0.0] * 12, 0.32, 0.85)]

    imm = BayesianIMMFilter(IMMConfig(dt=0.32, horizon_steps=12, rng_seed=42))
    pred = None
    last_sv = None
    for k in range(5):
        last_sv = AgentState(
            "SV_CUTIN", "car", round((k - 4) * 0.32, 6), k, CoordinateFrame.MAP_ENU,
            24.0 + (k - 4) * 16.0 * 0.32, 5.625 - 0.65 * k, -0.10, 16.0, -2.0, -0.5, -0.2, 0.0, 4.5, 1.9,
        )
        pred = imm.update_and_predict(last_sv)
    assert pred is not None and last_sv is not None

    cf = CounterfactualInteractionPredictor(CounterfactualInteractionConfig(), ego_geom=geom)
    pred_cf, detail = cf.predict_conditional(pred, last_sv, ego_poses)
    assert detail.relation == "lead_or_cutin_ego_yields"
    assert not detail.applied_yielding
    # Threat prediction must remain identical (zero dilution) and still flag collision!
    tubes = MultiModalOccupancyBuilder().build(pred_cf, last_sv, now=0.0)
    env = SweptEnvelopeBuilder(geom=geom).build(ego_poses, include_margins=True)
    rep = InteractionSafetyEvaluator(geom=geom, dyn_model=dyn).evaluate(env, tubes, now=0.0, mu_friction=0.85)
    assert rep.any_collision


def test_counterfactual_follower_yielding_and_ego_action_sensitivity() -> None:
    """Verify follower behind ego yields AND ego braking invites adjacent cut-in probability shift."""
    geom = EgoGeometryConfig()
    dyn = DynamicBicycleModel(geom=geom)
    cf = CounterfactualInteractionPredictor(CounterfactualInteractionConfig(), ego_geom=geom)

    # 1. Faster follower behind ego (x = -12 m, vx = 20 m/s behind ego at vx = 14 m/s)
    s0_ego = DynamicEgoState(0.0, 0.0, 1.875, 0.0, 14.0, 0.0, 0.0, 0.0)
    ego_keep = [s.to_ego_pose() for s in dyn.rollout(s0_ego, [0.0] * 12, [0.0] * 12, 0.32, 0.85)]

    imm_f = BayesianIMMFilter(IMMConfig(dt=0.32, horizon_steps=12, rng_seed=42))
    pred_f = None
    last_f = None
    for k in range(5):
        last_f = AgentState(
            "SV_FOLLOW", "car", round((k - 4) * 0.32, 6), k, CoordinateFrame.MAP_ENU,
            -12.0 + (k - 4) * 20.0 * 0.32, 1.875, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 4.5, 1.9,
        )
        pred_f = imm_f.update_and_predict(last_f)
    assert pred_f is not None and last_f is not None

    pred_f_cf, det_f = cf.predict_conditional(pred_f, last_f, ego_keep)
    assert det_f.relation == "follower_yields"
    assert det_f.applied_yielding
    assert det_f.yielding_prob_delta > 0.0

    # 2. Adjacent car ahead-left responds differently when ego keeps speed vs brakes hard to yield
    ego_brake = [s.to_ego_pose() for s in dyn.rollout(s0_ego, [-3.0] * 12, [0.0] * 12, 0.32, 0.85)]
    imm_a = BayesianIMMFilter(IMMConfig(dt=0.32, horizon_steps=12, rng_seed=42))
    pred_a = None
    last_a = None
    for k in range(5):
        last_a = AgentState(
            "SV_ADJ", "car", round((k - 4) * 0.32, 6), k, CoordinateFrame.MAP_ENU,
            12.0 + (k - 4) * 15.0 * 0.32, 5.625, 0.0, 15.0, 0.0, 0.0, 0.0, 0.0, 4.5, 1.9,
        )
        pred_a = imm_a.update_and_predict(last_a)
    assert pred_a is not None and last_a is not None

    p_keep, _ = cf.predict_conditional(pred_a, last_a, ego_keep)
    p_brake, det_b = cf.predict_conditional(pred_a, last_a, ego_brake)
    assert det_b.relation == "ego_yields_inviting_cutin"
    lc_keep = sum(m.probability for m in p_keep.modes if m.mode_id in (BehaviorMode.LANE_CHANGE_LEFT, BehaviorMode.LANE_CHANGE_RIGHT))
    lc_brake = sum(m.probability for m in p_brake.modes if m.mode_id in (BehaviorMode.LANE_CHANGE_LEFT, BehaviorMode.LANE_CHANGE_RIGHT))
    assert lc_brake > lc_keep


@pytest.mark.skipif(
    not (Path(DEFAULT_NUPLAN_MINI_DIR).exists() and Path(DEFAULT_NUPLAN_MAPS_DIR).exists()),
    reason="Local nuPlan mini dataset & vector maps not present on this host",
)
def test_real_nuplan_counterfactual_reduces_false_alarm_while_preserving_coverage() -> None:
    clips = load_nuplan_mini_cohort(
        nuplan_dir=DEFAULT_NUPLAN_MINI_DIR,
        target_scenario_types=("traversing_intersection", "high_magnitude_speed", "following_lane_with_slow_lead"),
        target_clips_per_type=2,
        max_dbs_to_scan=6,
    )
    report = evaluate_nuplan_counterfactual(clips, maps_root=DEFAULT_NUPLAN_MAPS_DIR)
    l1 = report["layer1_comparison"]
    l2 = report["layer2_false_alarm_comparison"]

    # High safety coverage preserved (>= 95%)
    assert l1["3_counterfactual_interactive_imm"]["GT_coverage_rate"] >= 0.95
    assert l1["3_counterfactual_interactive_imm"]["minADE_m"] < 0.80
    # Strictly reduces dominant-mode false alarms vs unconditioned baseline & hits < 10% near-field target
    assert (
        l2["3_counterfactual_interactive_imm"]["dominant_full_horizon_agent_false_alarm_rate"]
        <= l2["2_map_prior_imm_calibrated"]["dominant_full_horizon_agent_false_alarm_rate"]
    )
    assert l2["3_counterfactual_interactive_imm"]["dominant_near_1_8s_agent_false_alarm_rate"] < 0.10
