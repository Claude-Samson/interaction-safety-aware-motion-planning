"""Tests for single-rigid-body passenger car geometry, kinematic bicycle model, and curb sweep."""

from __future__ import annotations

import numpy as np

from isa_mpc.ego.geometry import EgoGeometryConfig, EgoPose, compute_ego_polygon
from isa_mpc.ego.swept_envelope import (
    SweptEnvelopeBuilder,
    check_corridor_curb_intrusion,
    compute_turn_sweep_metrics,
)
from isa_mpc.ego.vehicle_model import KinematicBicycleModel
from isa_mpc.occupancy.polygon_occupancy import oriented_box_polygon, polygon_area


def test_ego_geometry_dimensions_and_margins() -> None:
    geom = EgoGeometryConfig()
    geom.validate()
    assert abs(geom.length_m - 4.80) < 1e-6
    assert abs(geom.width_m - 1.90) < 1e-6
    assert abs(geom.wheelbase_m - 2.85) < 1e-6

    pose = EgoPose(0.0, 10.0, 2.0, 0.0, 15.0)
    poly_exact = compute_ego_polygon(pose, geom, include_margins=False)
    poly_marg = compute_ego_polygon(pose, geom, include_margins=True)

    assert poly_exact.shape == (4, 2)
    assert abs(polygon_area(poly_exact) - geom.length_m * geom.width_m) < 1e-6
    assert polygon_area(poly_marg) > polygon_area(poly_exact)
    # Front bumper x = x + wheelbase + front_overhang = 10.0 + 3.80 = 13.80
    assert abs(float(poly_exact[:, 0].max()) - 13.80) < 1e-6
    # Rear bumper x = x - rear_overhang = 10.0 - 1.00 = 9.00
    assert abs(float(poly_exact[:, 0].min()) - 9.00) < 1e-6


def test_urban_90deg_turn_sweep_and_curb_intrusion() -> None:
    geom = EgoGeometryConfig()
    kin = KinematicBicycleModel(geom=geom)
    steers = [0.0] * 4 + [0.35] * 14 + [0.0] * 6
    poses = kin.rollout(EgoPose(0.0, 0.0, 0.0, 0.0, 6.0), [6.0] * len(steers), steers, dt=0.2)

    metrics = compute_turn_sweep_metrics(poses, geom)
    assert metrics["max_front_overhang_swing_m"] > 0.0
    assert 5.0 < metrics["min_rear_axle_turn_radius_m"] < 12.0

    env = SweptEnvelopeBuilder(geom=geom).build(poses, include_margins=False)
    apex = poses[12]
    island_hit = oriented_box_polygon(apex.x + 0.3, apex.y - 0.6, apex.psi, 0.6, 0.6)
    rep_hit = check_corridor_curb_intrusion(env, forbidden_polygons=[island_hit])
    assert rep_hit.intruded
    assert rep_hit.worst_step_index >= 0

    island_far = oriented_box_polygon(-50.0, -50.0, 0.0, 1.0, 1.0)
    rep_clear = check_corridor_curb_intrusion(env, forbidden_polygons=[island_far])
    assert not rep_clear.intruded
