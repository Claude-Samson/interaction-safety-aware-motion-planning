"""Read-only loader for HighD tracks shipped in CASE 4 (ID452..ID459).

Strictly read-only; never modifies any file under ``Implementation/``.
Note: HighD is a passenger-car/highway traffic baseline and does NOT represent
49 t articulated semi-truck field validation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Sequence

import numpy as np

from isa_mpc.interfaces.contracts import AgentState, CoordinateFrame


CASE4_VEHICLE_IDS: tuple[str, ...] = (
    "ID452",
    "ID454",
    "ID455",
    "ID456",
    "ID457",
    "ID458",
    "ID459",
)


@dataclass(frozen=True)
class HighDTrack:
    agent_id: str
    states: tuple[AgentState, ...]
    gt_xy: np.ndarray  # shape (N_frames, 2)


def load_case4_highd_tracks(
    case4_dir: str = "Implementation/CASE_4_ISAMPC_HDDATA_SIM",
    dt: float = 0.32,
    vehicle_ids: Sequence[str] = CASE4_VEHICLE_IDS,
) -> list[HighDTrack]:
    """Load HighD CASE 4 tracks into contract-validated ``AgentState`` sequences."""
    tracks: list[HighDTrack] = []
    for vid in vehicle_ids:
        fpath = os.path.join(case4_dir, f"{vid}.npy")
        raw = np.load(fpath, allow_pickle=True).item()
        xs = np.asarray(raw["x"], dtype=np.float64)
        ys = np.asarray(raw["y"], dtype=np.float64)
        vxs = np.asarray(raw["vx"], dtype=np.float64)
        vys = np.asarray(raw["vy"], dtype=np.float64)
        axs = np.asarray(raw["ax"], dtype=np.float64)
        ays = np.asarray(raw["ay"], dtype=np.float64)
        n_frames = int(xs.shape[0])

        states: list[AgentState] = []
        for k in range(n_frames):
            yaw = math.atan2(float(vys[k]), max(float(vxs[k]), 1e-3))
            st = AgentState(
                agent_id=vid,
                agent_class="car",
                timestamp=round(k * dt, 6),
                frame_id=k,
                coordinate_frame=CoordinateFrame.MAP_ENU,
                x=float(xs[k]),
                y=float(ys[k]),
                yaw=yaw,
                vx=float(vxs[k]),
                vy=float(vys[k]),
                ax=float(axs[k]),
                ay=float(ays[k]),
                yaw_rate=0.0,
                length=4.3,
                width=1.8,
            )
            st.validate()
            states.append(st)

        gt_xy = np.stack([xs, ys], axis=-1)
        tracks.append(HighDTrack(agent_id=vid, states=tuple(states), gt_xy=gt_xy))
    return tracks
