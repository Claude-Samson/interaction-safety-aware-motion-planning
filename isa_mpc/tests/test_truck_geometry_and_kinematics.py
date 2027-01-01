"""Unit tests for 49 t single-articulated semi-truck geometry, kinematics, off-tracking & curb intrusion."""

from __future__ import annotations

import math

import numpy as np

from isa_mpc.occupancy.polygon_occupancy import oriented_box_polygon, polygons_intersect
from isa_mpc.truck.articulated_model import KinematicArticulatedModel
from isa_mpc.truck.geometry import (
    ArticulatedPose,
    TruckGeometryConfig,
    compute_hitch_and_trailer_ref,
    compute_truck_polygons,
)
from isa_mpc.truck.swept_envelope import (
    SweptEnvelopeBuilder,
    check_corridor_curb_intrusion,
    compute_offtracking_and_swingout,
)


def test_truck_geometry_dimensions_and_hitch_constraint() -> None:
    geom = TruckGeometryConfig()
    geom.validate()
    assert abs(geom.tractor_length_m - 7.5) < 1e-6
    assert abs(geom.trailer_length_m - 13.0) < 1e-6
    assert 16.5 <= geom.overall_straight_length_m <= 21.0

    pose = ArticulatedPose(
        timestamp=0.0,
        x_tractor=10.0,
        y_tractor=2.0,
        psi_tractor=0.4,
        psi_trailer=0.1,
        v_mps=10.0,
    )
    p_hitch, p_trailer = compute_hitch_and_trailer_ref(pose, geom)
    # Distance from fifth-wheel hitch to trailer axle reference MUST equal trailer_wheelbase_m exactly
    assert abs(float(np.linalg.norm(p_hitch - p_trailer)) - geom.trailer_wheelbase_m) < 1e-9

    tr_poly, tl_poly = compute_truck_polygons(pose, geom, include_margins=False)
    assert tr_poly.shape == (4, 2)
    assert tl_poly.shape == (4, 2)
    # Articulated tractor and trailer overlap around fifth-wheel coupling region
    assert polygons_intersect(tr_poly, tl_poly)


def test_90deg_urban_turn_offtracking_swingout_and_trailer_curb_detection() -> None:
    """90-degree left turn must exhibit realistic trailer off-tracking (>1.5 m) & catch inner curb intrusion."""
    geom = TruckGeometryConfig()
    kin = KinematicArticulatedModel(geom)
    p0 = ArticulatedPose(
        timestamp=0.0,
        x_tractor=0.0,
        y_tractor=0.0,
        psi_tractor=0.0,
        psi_trailer=0.0,
        v_mps=5.0,
    )
    dt = 0.2
    # Drive straight 1s, turn left at delta=0.36 rad (R ≈ 11.2 m) for ~18 steps (~90 deg), then straighten 3s
    steers = [0.0] * 5 + [0.36] * 18 + [0.0] * 15
    speeds = [5.0] * len(steers)
    poses = kin.rollout(p0, speeds, steers, dt)

    # Confirm near-90-deg turn completed
    assert abs(poses[-1].psi_tractor - math.pi / 2.0) < 0.35

    metrics = compute_offtracking_and_swingout(poses, geom)
    assert 1.5 < metrics["max_offtracking_m"] < 6.0, f"Expected realistic curve off-tracking, got {metrics}"
    assert metrics["max_tail_swingout_m"] > 0.2, f"Expected measurable trailer tail swing-out, got {metrics}"
    assert metrics["max_articulation_deg"] > 20.0

    # Place an inner-corner curb island at the apex of curve trailer off-tracking (strictly inside tractor path):
    # Skip initial straight warmup before trailer reaches turn entry.
    tractor_pts = np.array([[p.x_tractor, p.y_tractor] for p in poses], dtype=np.float64)
    cum_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(tractor_pts, axis=0), axis=-1))])
    best_pt = None
    best_dist = -1.0
    for idx, p in enumerate(poses):
        if cum_s[idx] < geom.trailer_wheelbase_m + geom.trailer_rear_overhang_m:
            continue
        _, p_tl = compute_hitch_and_trailer_ref(p, geom)
        d_tr = float(np.min(np.linalg.norm(tractor_pts - p_tl[None, :], axis=-1)))
        if d_tr > best_dist:
            best_dist = d_tr
            best_pt = p_tl
    assert best_pt is not None and best_dist > 1.5
    curb_island = oriented_box_polygon(
        cx=float(best_pt[0]),
        cy=float(best_pt[1]),
        yaw=0.0,
        length=0.6,
        width=0.6,
    )
    env = SweptEnvelopeBuilder(geom).build(poses, include_margins=True)
    curb_rep = check_corridor_curb_intrusion(env, forbidden_polygons=[curb_island])
    assert curb_rep.intruded
    assert curb_rep.trailer_intruded
    assert not curb_rep.tractor_intruded  # Proves tractor-only model would have missed this collision!
