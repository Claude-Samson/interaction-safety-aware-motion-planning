"""Tests for nuPlan GPKG vector-map parser, WGS84->UTM projection, map-prior IMM, and calibration."""

from __future__ import annotations

import math
from pathlib import Path
import struct

import numpy as np
import pytest

from isa_mpc.eval.nuplan_loader import DEFAULT_NUPLAN_MINI_DIR, load_nuplan_mini_cohort
from isa_mpc.eval.nuplan_map_calibrated_eval import evaluate_map_prior_and_calibration
from isa_mpc.eval.nuplan_map_prior import (
    DEFAULT_NUPLAN_MAPS_DIR,
    parse_gpkg_linestring,
    wgs84_to_utm,
)


def test_wgs84_to_utm_and_gpkg_wkb_parser() -> None:
    # Known Las Vegas Strip coordinates in EPSG:32611 (Zone 11N)
    e, n = wgs84_to_utm(np.array([-115.172073]), np.array([36.108062]), epsg=32611)
    assert 660000.0 < float(e[0]) < 670000.0
    assert 3995000.0 < float(n[0]) < 4005000.0

    # Construct a valid OGC GeoPackage WKB LineString (flags=0x01: little-endian, no envelope)
    pts = [(-115.172, 36.108), (-115.171, 36.109), (-115.170, 36.110)]
    blob = bytearray(b"GP\x00\x01")
    blob += struct.pack("<i", 4326)
    blob += struct.pack("<BII", 1, 2, len(pts))
    for lon, lat in pts:
        blob += struct.pack("<dd", lon, lat)

    srs_id, parsed = parse_gpkg_linestring(bytes(blob))
    assert srs_id == 4326
    assert parsed.shape == (3, 2)
    assert abs(parsed[1, 0] - (-115.171)) < 1e-12
    assert abs(parsed[2, 1] - 36.110) < 1e-12


@pytest.mark.skipif(
    not (Path(DEFAULT_NUPLAN_MINI_DIR).exists() and Path(DEFAULT_NUPLAN_MAPS_DIR).exists()),
    reason="Local nuPlan mini dataset & vector maps not present on this host",
)
def test_real_nuplan_map_prior_and_temperature_calibration_improve_metrics() -> None:
    clips = load_nuplan_mini_cohort(
        nuplan_dir=DEFAULT_NUPLAN_MINI_DIR,
        target_scenario_types=("traversing_intersection", "high_magnitude_speed", "following_lane_with_slow_lead"),
        target_clips_per_type=2,
        max_dbs_to_scan=6,
    )
    assert len(clips) >= 4
    report = evaluate_map_prior_and_calibration(clips, maps_root=DEFAULT_NUPLAN_MAPS_DIR)
    assert report["map_matching_rate"] > 0.80

    l1 = report["layer1_prediction_and_calibration"]
    # Vector map lane-tangent prior must significantly reduce minADE vs ego-axis baseline
    assert l1["2_map_prior_imm_uncalibrated"]["minADE_m"] < l1["1_baseline_imm_uncalibrated"]["minADE_m"]
    # Out-of-fold temperature calibration must strictly improve ECE and Brier Score
    assert l1["3_map_prior_imm_calibrated"]["ECE"] < l1["2_map_prior_imm_uncalibrated"]["ECE"]
    assert l1["3_map_prior_imm_calibrated"]["brier_score"] < l1["2_map_prior_imm_uncalibrated"]["brier_score"]
