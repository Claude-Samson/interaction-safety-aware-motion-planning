"""Tests for zero-dependency nuPlan v1.1 SQLite adapter & full-stack evaluation runner.

Includes:
1. Self-contained synthetic nuPlan-schema SQLite test (always runs on any machine) verifying
   ego body-vs-global velocity handling, rigid road-frame alignment, and full-stack eval;
2. Real nuPlan v1.1 mini dataset test (runs automatically whenever local nuPlan DBs exist).
"""

from __future__ import annotations

import math
from pathlib import Path
import sqlite3

import pytest

from isa_mpc.eval.nuplan_eval_runner import evaluate_nuplan_cohort
from isa_mpc.eval.nuplan_loader import (
    DEFAULT_NUPLAN_MINI_DIR,
    extract_clips_from_db,
    load_nuplan_mini_cohort,
)


def _create_mini_nuplan_schema_db(db_path: Path) -> None:
    """Create a tiny valid nuPlan v1.1 SQLite DB with rotated road heading (yaw = +pi/2)."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT, description TEXT);
        CREATE TABLE scene (token BLOB PRIMARY KEY, log_token BLOB, name TEXT);
        CREATE TABLE ego_pose (
            token BLOB PRIMARY KEY, timestamp INTEGER,
            x REAL, y REAL, z REAL,
            qw REAL, qx REAL, qy REAL, qz REAL,
            vx REAL, vy REAL, vz REAL,
            acceleration_x REAL, acceleration_y REAL, acceleration_z REAL,
            angular_rate_x REAL, angular_rate_y REAL, angular_rate_z REAL
        );
        CREATE TABLE lidar_pc (
            token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB,
            ego_pose_token BLOB, lidar_token BLOB, scene_token BLOB,
            filename TEXT, timestamp INTEGER
        );
        CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB, width REAL, length REAL, height REAL);
        CREATE TABLE lidar_box (
            token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,
            next_token BLOB, prev_token BLOB,
            x REAL, y REAL, z REAL, width REAL, length REAL, height REAL,
            vx REAL, vy REAL, vz REAL, yaw REAL, confidence REAL
        );
        CREATE TABLE scenario_tag (token BLOB PRIMARY KEY, lidar_pc_token BLOB, type TEXT, agent_track_token BLOB);
        """
    )

    cat_tok = b"cat_veh_"
    sc_tok = b"scene_01"
    tr1_tok = b"track_01"
    cur.execute("INSERT INTO category VALUES (?, 'vehicle', 'car')", (cat_tok,))
    cur.execute("INSERT INTO scene VALUES (?, ?, 'test_scene')", (sc_tok, b"log01"))
    cur.execute("INSERT INTO track VALUES (?, ?, 1.9, 4.6, 1.5)", (tr1_tok, cat_tok))

    # Road oriented along +y (yaw = +pi/2) to explicitly test coordinate rotation!
    yaw = math.pi / 2.0
    qw = math.cos(yaw / 2.0)
    qz = math.sin(yaw / 2.0)
    v_ego = 12.0

    # 120 frames at 20 Hz (6.0 seconds) -> stride 6 gives 20 frames (warmup=6, horizon=12)
    for k in range(120):
        t_us = 1_000_000 + k * 50_000
        t_s = k * 0.05
        ep_tok = f"ep_{k:04d}".encode()
        pc_tok = f"pc_{k:04d}".encode()
        # Ego drives north (+y) at 12 m/s; ego_pose.vx is BODY longitudinal speed (12.0, 0.0)
        cur.execute(
            "INSERT INTO ego_pose VALUES (?, ?, ?, ?, 0.0, ?, 0.0, 0.0, ?, ?, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)",
            (ep_tok, t_us, 100.0, 200.0 + v_ego * t_s, qw, qz, v_ego),
        )
        cur.execute(
            "INSERT INTO lidar_pc VALUES (?, NULL, NULL, ?, NULL, ?, 'f.pcd', ?)",
            (pc_tok, ep_tok, sc_tok, t_us),
        )
        # Surrounding car in adjacent lane (x=96.25 -> left of north-bound ego), global v=(0.0, 14.0)
        cur.execute(
            "INSERT INTO lidar_box VALUES (?, ?, ?, NULL, NULL, ?, ?, 0.0, 1.9, 4.6, 1.5, 0.0, 14.0, 0.0, ?, 1.0)",
            (f"bx_{k:04d}".encode(), pc_tok, tr1_tok, 96.25, 215.0 + 14.0 * t_s, yaw),
        )
        if k == 36:
            cur.execute("INSERT INTO scenario_tag VALUES (?, ?, 'high_magnitude_speed', ?)", (b"tag01", pc_tok, tr1_tok))

    conn.commit()
    conn.close()


def test_nuplan_sqlite_loader_and_eval_on_synthetic_schema(tmp_path: Path) -> None:
    db_file = tmp_path / "mini_test.db"
    _create_mini_nuplan_schema_db(db_file)

    clips = extract_clips_from_db(
        db_file,
        target_scenario_types=("high_magnitude_speed",),
        max_clips_per_type=2,
        subsample_stride=6,
        warmup_steps=6,
        horizon_steps=12,
    )
    assert len(clips) == 1
    clip = clips[0]
    assert abs(clip.dt_s - 0.30) < 1e-3

    # Verify rigid rotation aligned north-bound ego to +x (psi ≈ 0, v ≈ 12 m/s)
    p_eval = clip.ego_poses[clip.eval_step_idx]
    assert abs(p_eval.x) < 1e-6 and abs(p_eval.y) < 1e-6
    assert abs(p_eval.psi) < 1e-6
    assert abs(p_eval.v_mps - 12.0) < 1e-6

    # Verify adjacent car rotated from global (x=96.25, vy=14) to local (+y=+3.75 left lane, vx=+14)
    sv_seq = next(iter(clip.surrounding_tracks.values()))
    sv_eval = sv_seq[clip.eval_step_idx]
    assert abs(sv_eval.y - 3.75) < 1e-4
    assert abs(sv_eval.vx - 14.0) < 1e-4
    assert abs(sv_eval.vy) < 1e-4

    # Full-stack Layer 1-3 evaluation runs cleanly
    report = evaluate_nuplan_cohort(clips)
    assert report["n_clips_evaluated"] == 1
    assert report["n_surrounding_agent_trajectories"] == 1


@pytest.mark.skipif(
    not Path(DEFAULT_NUPLAN_MINI_DIR).exists(),
    reason="Local nuPlan v1.1 mini dataset not present on this host",
)
def test_real_nuplan_v1_1_mini_cohort_evaluation() -> None:
    clips = load_nuplan_mini_cohort(
        nuplan_dir=DEFAULT_NUPLAN_MINI_DIR,
        target_scenario_types=("high_magnitude_speed", "near_high_speed_vehicle", "traversing_intersection"),
        target_clips_per_type=2,
        max_dbs_to_scan=6,
    )
    assert len(clips) >= 4
    report = evaluate_nuplan_cohort(clips)
    assert report["n_clips_evaluated"] >= 4
    assert report["n_surrounding_agent_trajectories"] >= 10
    ab = report["layer1_four_way_ablation"]
    # Dual-path + reachable fallback must strictly reduce false-safe rate vs NN-only on real nuPlan logs
    assert ab["4_nn_imm_reachable"]["false_safe_rate"] < ab["1_nn_only"]["false_safe_rate"]
