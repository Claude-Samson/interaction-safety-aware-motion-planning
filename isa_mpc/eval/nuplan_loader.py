"""Zero-dependency SQLite loader for official nuPlan v1.1 ``.db`` scenario logs.

Reads ``scene``, ``scenario_tag``, ``lidar_pc``, ``ego_pose``, ``lidar_box``,
``track``, and ``category`` tables directly via Python's built-in ``sqlite3``.

Verified nuPlan v1.1 coordinate conventions:
- ``ego_pose.(vx, vy)`` and ``(acceleration_x, acceleration_y)`` are in the
  **ego body frame** (rotated into map ENU by ``R(ego_yaw)``).
- ``lidar_box.(x, y, yaw, vx, vy)`` are in **global map ENU**.
- Every extracted clip is rigidly transformed into a scene-local road frame
  anchored at the ego vehicle's pose ``(x0, y0, psi0)`` at the evaluation step,
  preserving exact Euclidean distances, speeds, polygons, and SAT clearances
  while aligning forward travel with ``+x`` for ``BayesianIMMFilter``.
"""

from __future__ import annotations

from dataclasses import dataclass
import glob
import math
from pathlib import Path
import sqlite3
from typing import Optional, Sequence

import numpy as np

from isa_mpc.ego.geometry import EgoPose, wrap_angle
from isa_mpc.interfaces.contracts import AgentState, CoordinateFrame

DEFAULT_NUPLAN_MINI_DIR = "/data/datasets/nuplan/dataset/nuplan-v1.1_mini/splits/mini"

DEFAULT_TARGET_SCENARIO_TYPES: tuple[str, ...] = (
    "high_magnitude_speed",
    "near_high_speed_vehicle",
    "following_lane_with_slow_lead",
    "traversing_intersection",
    "near_long_vehicle",
    "medium_magnitude_speed",
)


@dataclass(frozen=True)
class NuPlanScenarioClip:
    """One time-aligned, ego-frame-aligned scenario clip extracted from a nuPlan DB."""

    clip_id: str
    db_name: str
    scene_token: str
    scenario_type: str
    dt_s: float
    eval_step_idx: int                       # index separating history warmup & future horizon
    ego_poses: tuple[EgoPose, ...]           # length T = warmup + horizon + 1
    surrounding_tracks: dict[str, tuple[AgentState, ...]]  # aligned to same step indices
    track_step_indices: dict[str, tuple[int, ...]]         # frame indices where each agent exists
    map_version: str = "us-nv-las-vegas-strip"
    anchor_x_utm: float = 0.0
    anchor_y_utm: float = 0.0
    anchor_psi: float = 0.0
    epsg: int = 32611


def _quat_to_yaw(qw: float, qx: float, qy: float, qz: float) -> float:
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def _map_nuplan_category(cat_name: str) -> str:
    name = (cat_name or "").lower()
    if name == "vehicle":
        return "car"
    if name in ("pedestrian", "bicycle"):
        return "vru"
    return "unknown"


def _to_local(
    x: float,
    y: float,
    x0: float,
    y0: float,
    cos0: float,
    sin0: float,
) -> tuple[float, float]:
    dx = x - x0
    dy = y - y0
    return (dx * cos0 + dy * sin0, -dx * sin0 + dy * cos0)


def _rot_vec(vx: float, vy: float, cos0: float, sin0: float) -> tuple[float, float]:
    return (vx * cos0 + vy * sin0, -vx * sin0 + vy * cos0)


def extract_clips_from_db(
    db_path: str | Path,
    target_scenario_types: Sequence[str] = DEFAULT_TARGET_SCENARIO_TYPES,
    max_clips_per_type: int = 2,
    subsample_stride: int = 6,   # 20 Hz / 6 -> dt ≈ 0.30 s
    warmup_steps: int = 6,       # 1.8 s history
    horizon_steps: int = 12,     # 3.6 s future GT horizon
    max_agent_radius_m: float = 55.0,
    min_agent_speed_mps: float = 0.5,
    max_agents_per_clip: int = 12,
    min_ego_speed_mps: float = 1.0,
) -> list[NuPlanScenarioClip]:
    """Extract ego-aligned scenario clips from a single nuPlan ``.db`` SQLite file."""
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"nuPlan DB not found: {path}")

    total_needed = warmup_steps + horizon_steps + 1
    clips: list[NuPlanScenarioClip] = []
    counts_by_type: dict[str, int] = {t: 0 for t in target_scenario_types}
    used_scenes: set[str] = set()

    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()

        # Read log map_version if log table exists (absent in minimal synthetic test DBs)
        map_version = "us-nv-las-vegas-strip"
        epsg_code = 32611
        tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "log" in tables:
            lrow = cur.execute("SELECT map_version FROM log LIMIT 1").fetchone()
            if lrow and lrow[0]:
                map_version = str(lrow[0])
        ep_cols = {r[1] for r in cur.execute("PRAGMA table_info(ego_pose)").fetchall()}
        if "epsg" in ep_cols:
            erow = cur.execute("SELECT epsg FROM ego_pose WHERE epsg IS NOT NULL LIMIT 1").fetchone()
            if erow and erow[0]:
                epsg_code = int(erow[0])

        # Find candidate (scene_token, scenario_type) pairs with matching official tags
        placeholders = ",".join("?" for _ in target_scenario_types)
        candidate_rows = cur.execute(
            f"""
            SELECT DISTINCT lp.scene_token, st.type
            FROM scenario_tag st
            JOIN lidar_pc lp ON st.lidar_pc_token = lp.token
            WHERE st.type IN ({placeholders})
            ORDER BY st.type, lp.scene_token
            """,
            tuple(target_scenario_types),
        ).fetchall()

        for scene_token, sc_type in candidate_rows:
            if counts_by_type.get(sc_type, 0) >= max_clips_per_type:
                continue
            if scene_token in used_scenes:
                continue

            # Fetch all lidar_pc + ego_pose rows in this scene ordered by timestamp
            pc_rows = cur.execute(
                """
                SELECT lp.token, lp.timestamp, ep.x, ep.y, ep.qw, ep.qx, ep.qy, ep.qz,
                       ep.vx, ep.vy, ep.acceleration_x, ep.acceleration_y, ep.angular_rate_z
                FROM lidar_pc lp
                JOIN ego_pose ep ON lp.ego_pose_token = ep.token
                WHERE lp.scene_token = ?
                ORDER BY lp.timestamp ASC
                """,
                (scene_token,),
            ).fetchall()

            sub = pc_rows[:: max(subsample_stride, 1)]
            if len(sub) < total_needed:
                continue

            # Choose a window where ego is moving (>= min_ego_speed_mps) at eval_step_idx
            chosen_window = None
            for start in range(0, len(sub) - total_needed + 1, 3):
                win = sub[start : start + total_needed]
                ego_v_eval = math.hypot(float(win[warmup_steps][8]), float(win[warmup_steps][9]))
                if ego_v_eval >= min_ego_speed_mps:
                    chosen_window = win
                    break
            if chosen_window is None:
                continue

            # Anchor local road frame at eval_step_idx ego pose
            anchor = chosen_window[warmup_steps]
            x0, y0 = float(anchor[2]), float(anchor[3])
            psi0 = _quat_to_yaw(float(anchor[4]), float(anchor[5]), float(anchor[6]), float(anchor[7]))
            cos0, sin0 = math.cos(psi0), math.sin(psi0)
            t_anchor_us = int(anchor[1])

            ts_s = [(int(r[1]) - t_anchor_us) * 1e-6 for r in chosen_window]
            dts = np.diff(ts_s)
            if not np.all(dts > 0.05):
                continue
            dt_med = float(np.median(dts))

            # Build aligned EgoPose sequence
            ego_poses: list[EgoPose] = []
            for r, t_s in zip(chosen_window, ts_s):
                gx, gy = float(r[2]), float(r[3])
                gpsi = _quat_to_yaw(float(r[4]), float(r[5]), float(r[6]), float(r[7]))
                lx, ly = _to_local(gx, gy, x0, y0, cos0, sin0)
                lpsi = wrap_angle(gpsi - psi0)
                # ego_pose.vx is longitudinal body speed; acceleration_x/y are body ax/ay
                v_lon = float(r[8])
                ax_b = float(r[10])
                ay_b = float(r[11])
                yaw_r = float(r[12])
                ego_poses.append(
                    EgoPose(
                        timestamp=round(float(t_s), 6),
                        x=lx,
                        y=ly,
                        psi=lpsi,
                        v_mps=max(0.0, v_lon),
                        delta_rad=0.0,
                        yaw_rate=yaw_r,
                        ax_mps2=ax_b,
                        ay_mps2=ay_b,
                    )
                )

            # Query lidar_box for the selected lidar_pc tokens (vehicles only for road interaction)
            pc_tokens = [r[0] for r in chosen_window]
            pc_idx_map = {tok: idx for idx, tok in enumerate(pc_tokens)}
            tok_ph = ",".join("?" for _ in pc_tokens)
            box_rows = cur.execute(
                f"""
                SELECT lb.lidar_pc_token, lb.track_token, lb.x, lb.y, lb.yaw,
                       lb.vx, lb.vy, lb.length, lb.width, c.name
                FROM lidar_box lb
                JOIN track tr ON lb.track_token = tr.token
                JOIN category c ON tr.category_token = c.token
                WHERE lb.lidar_pc_token IN ({tok_ph}) AND c.name = 'vehicle'
                """,
                tuple(pc_tokens),
            ).fetchall()

            # Group boxes by track_token
            raw_tracks: dict[bytes, dict[int, tuple[float, float, float, float, float, float, float, str]]] = {}
            for pc_tok, tr_tok, bx, by, byaw, bvx, bvy, blen, bwid, cname in box_rows:
                idx = pc_idx_map[pc_tok]
                raw_tracks.setdefault(tr_tok, {})[idx] = (
                    float(bx), float(by), float(byaw),
                    float(bvx), float(bvy), float(blen), float(bwid), str(cname),
                )

            # Filter tracks that exist across the full warmup + horizon and are near ego at eval_step_idx
            candidate_agents: list[tuple[float, str, tuple[AgentState, ...], tuple[int, ...]]] = []
            for tr_tok, frame_map in raw_tracks.items():
                if len(frame_map) < total_needed:
                    continue
                eval_box = frame_map[warmup_steps]
                ex, ey = _to_local(eval_box[0], eval_box[1], x0, y0, cos0, sin0)
                dist_eval = math.hypot(ex, ey)
                if dist_eval > max_agent_radius_m or dist_eval < 1.0:
                    continue

                # Check average speed so we focus on dynamic surrounding vehicles
                speeds = [math.hypot(frame_map[i][3], frame_map[i][4]) for i in range(total_needed)]
                if float(np.mean(speeds)) < min_agent_speed_mps:
                    continue

                agent_id = f"NP_{tr_tok.hex()[:8]}"
                states_list: list[AgentState] = []
                # Precompute local positions & velocities for finite-difference accelerations
                loc_xy = []
                loc_v = []
                for i in range(total_needed):
                    bx, by, byaw, bvx, bvy, blen, bwid, cname = frame_map[i]
                    lx, ly = _to_local(bx, by, x0, y0, cos0, sin0)
                    lvx, lvy = _rot_vec(bvx, bvy, cos0, sin0)
                    loc_xy.append((lx, ly))
                    loc_v.append((lvx, lvy))

                for i in range(total_needed):
                    bx, by, byaw, bvx, bvy, blen, bwid, cname = frame_map[i]
                    lx, ly = loc_xy[i]
                    lvx, lvy = loc_v[i]
                    lyaw = wrap_angle(byaw - psi0)
                    if i > 0:
                        dt_i = max(ts_s[i] - ts_s[i - 1], 1e-3)
                        ax_i = (loc_v[i][0] - loc_v[i - 1][0]) / dt_i
                        ay_i = (loc_v[i][1] - loc_v[i - 1][1]) / dt_i
                    else:
                        ax_i, ay_i = 0.0, 0.0

                    states_list.append(
                        AgentState(
                            agent_id=agent_id,
                            agent_class=_map_nuplan_category(cname),
                            timestamp=round(float(ts_s[i]), 6),
                            frame_id=i,
                            coordinate_frame=CoordinateFrame.MAP_ENU,
                            x=lx,
                            y=ly,
                            yaw=lyaw,
                            vx=lvx,
                            vy=lvy,
                            ax=float(np.clip(ax_i, -10.0, 10.0)),
                            ay=float(np.clip(ay_i, -8.0, 8.0)),
                            yaw_rate=0.0,
                            length=max(2.0, min(blen, 22.0)),
                            width=max(1.2, min(bwid, 3.5)),
                        )
                    )
                candidate_agents.append(
                    (dist_eval, agent_id, tuple(states_list), tuple(range(total_needed)))
                )

            if not candidate_agents:
                continue

            # Keep closest max_agents_per_clip interacting vehicles
            candidate_agents.sort(key=lambda item: item[0])
            selected = candidate_agents[:max_agents_per_clip]
            surrounding_tracks = {aid: st_seq for _, aid, st_seq, _ in selected}
            track_step_indices = {aid: idx_seq for _, aid, _, idx_seq in selected}

            scene_hex = scene_token.hex()[:8] if isinstance(scene_token, (bytes, bytearray)) else str(scene_token)[:8]
            clip = NuPlanScenarioClip(
                clip_id=f"{path.stem}_{sc_type}_{scene_hex}",
                db_name=path.name,
                scene_token=scene_hex,
                scenario_type=str(sc_type),
                dt_s=round(dt_med, 4),
                eval_step_idx=warmup_steps,
                ego_poses=tuple(ego_poses),
                surrounding_tracks=surrounding_tracks,
                track_step_indices=track_step_indices,
                map_version=map_version,
                anchor_x_utm=x0,
                anchor_y_utm=y0,
                anchor_psi=psi0,
                epsg=epsg_code,
            )
            clips.append(clip)
            counts_by_type[sc_type] = counts_by_type.get(sc_type, 0) + 1
            used_scenes.add(scene_token)

            if all(counts_by_type[t] >= max_clips_per_type for t in target_scenario_types):
                break
    finally:
        conn.close()

    return clips


def load_nuplan_mini_cohort(
    nuplan_dir: str | Path = DEFAULT_NUPLAN_MINI_DIR,
    target_scenario_types: Sequence[str] = DEFAULT_TARGET_SCENARIO_TYPES,
    target_clips_per_type: int = 4,
    max_dbs_to_scan: int = 16,
    subsample_stride: int = 6,
    warmup_steps: int = 6,
    horizon_steps: int = 12,
) -> list[NuPlanScenarioClip]:
    """Scan multiple nuPlan mini ``.db`` logs to build a balanced multi-scenario evaluation cohort."""
    base = Path(nuplan_dir)
    if base.is_file() and base.suffix == ".db":
        db_paths = [base]
    else:
        db_paths = [Path(p) for p in sorted(glob.glob(str(base / "*.db")))]
    if not db_paths:
        raise FileNotFoundError(f"No nuPlan .db files found under {base}")

    cohort: list[NuPlanScenarioClip] = []
    counts: dict[str, int] = {t: 0 for t in target_scenario_types}

    for db_p in db_paths[:max_dbs_to_scan]:
        remaining_types = [t for t in target_scenario_types if counts[t] < target_clips_per_type]
        if not remaining_types:
            break
        per_db_cap = max(1, min(2, max(target_clips_per_type - counts[t] for t in remaining_types)))
        extracted = extract_clips_from_db(
            db_p,
            target_scenario_types=remaining_types,
            max_clips_per_type=per_db_cap,
            subsample_stride=subsample_stride,
            warmup_steps=warmup_steps,
            horizon_steps=horizon_steps,
        )
        for clip in extracted:
            if counts.get(clip.scenario_type, 0) < target_clips_per_type:
                cohort.append(clip)
                counts[clip.scenario_type] = counts.get(clip.scenario_type, 0) + 1

    return cohort
