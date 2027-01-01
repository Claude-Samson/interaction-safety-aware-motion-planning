#!/usr/bin/env python3
"""G0-5 CASE 4 non-invasive reproduction runner.

Copies Implementation/CASE_4_ISAMPC_HDDATA_SIM into an isolated workdir,
executes the unmodified main.ipynb with a runtime hook injected before Cell 0,
archives the results, and runs numerical / alignment / baseline checks.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "Implementation" / "CASE_4_ISAMPC_HDDATA_SIM"
REPRO = REPO / "reproduction"
CASE_DIR = REPRO / "CASE_4"
SCRIPTS = REPRO / "scripts"
HOOK_FILE = SCRIPTS / "g0_case4_hook.py"

ID_FILES = [
    "ID452.npy", "ID454.npy", "ID455.npy", "ID456.npy",
    "ID457.npy", "ID458.npy", "ID459.npy",
]
NPY_NAMES = [
    "t.npy", "State_EV_LOC.npy", "Ref_Speed_EV.npy", "Ref_Lane_EV.npy", "State_SV.npy",
]
SRC_EXCLUDE_DIRS = {"__pycache__", ".ipynb_checkpoints"}
STALE_OUTPUTS = ["Movie.mp4"] + NPY_NAMES
PHASES = ("prediction_6_1", "mpc_6_2")
STEP_K = 27
TS = 0.32
N_HORIZON = 25
K_N = 28


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO).decode().strip()


def copy_workdir(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.iterdir()):
        if item.name in SRC_EXCLUDE_DIRS:
            continue
        if item.is_dir():
            continue
        shutil.copy2(item, dst / item.name)


def validate_inputs(src):
    out = {"files": {}, "all_valid": True}
    for name in ID_FILES:
        p = src / name
        info = {"exists": p.exists(), "readable": False}
        if p.exists():
            info["sha256"] = sha256_file(p)
            try:
                d = np.load(p, allow_pickle=True).item()
                info["readable"] = True
                info["keys"] = sorted(d.keys())
                info["field_lengths"] = {}
                all_len = True
                all_finite = True
                for k, v in d.items():
                    a = np.asarray(v)
                    info["field_lengths"][k] = list(a.shape)
                    if k in ("x", "y", "vx", "vy", "ax", "ay", "frames"):
                        if a.shape != (K_N,):
                            all_len = False
                        if k != "frames" and not np.all(np.isfinite(a.astype(float))):
                            all_finite = False
                info["lengths_ok"] = all_len
                info["finite_ok"] = all_finite
                if "frames" in d:
                    fr = np.asarray(d["frames"])
                    info["frames_start_end"] = [int(fr[0]), int(fr[-1])]
                    info["frames_strictly_increasing"] = bool(np.all(np.diff(fr.astype(int)) > 0))
                info["traveledDistance"] = np.asarray(d.get("traveledDistance", [])).tolist()
            except Exception as exc:
                info["error"] = f"{type(exc).__name__}: {exc}"
        ok = bool(info.get("exists") and info.get("readable") and info.get("lengths_ok") and info.get("finite_ok"))
        info["ok"] = ok
        out["all_valid"] = out["all_valid"] and ok
        out["files"][name] = info
    return out


def build_setup_code(run_dir, workdir, seed):
    config = {"run_dir": str(run_dir), "workdir": str(workdir), "seed": seed}
    cfg_json = json.dumps(config, ensure_ascii=False)
    return (
        "import json as _g0_json\n"
        f"CONFIG = _g0_json.loads(r'''{cfg_json}''')\n"
        f"_g0_hook_path = r'''{HOOK_FILE}'''\n"
        "__file__ = _g0_hook_path\n"
        "with open(_g0_hook_path, 'r', encoding='utf-8') as _f:\n"
        "    _src = _f.read()\n"
        "exec(compile(_src, _g0_hook_path, 'exec'), globals())\n"
    )


def execute_notebook(workdir, run_dir, setup_code, timeout=7200):
    import nbformat
    from nbclient import NotebookClient

    nb_path = workdir / "main.ipynb"
    nb = nbformat.read(nb_path, as_version=4)

    class HookedClient(NotebookClient):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._g0_setup_done = False

        async def async_execute_cell(self, cell, cell_index, execution_count=None, store_history=True):
            if not self._g0_setup_done:
                self._g0_setup_done = True
                setup_cell = nbformat.v4.new_code_cell(setup_code)
                setup_cell.metadata["g0_setup"] = True
                self.nb.cells.append(setup_cell)
                setup_idx = len(self.nb.cells) - 1
                try:
                    await super().async_execute_cell(
                        setup_cell, setup_idx, execution_count=0, store_history=False
                    )
                finally:
                    if len(self.nb.cells) > setup_idx:
                        self.nb.cells.pop(setup_idx)
                self.code_cells_executed = 0
            return await super().async_execute_cell(
                cell, cell_index, execution_count=execution_count, store_history=store_history
            )

    client = HookedClient(
        nb,
        timeout=timeout,
        startup_timeout=120,
        kernel_name="python3",
        allow_errors=False,
        record_timing=True,
        resources={"metadata": {"path": str(workdir)}},
    )
    os.environ["MPLBACKEND"] = "Agg"
    t0 = time.perf_counter()
    client.execute(cwd=str(workdir))
    elapsed = time.perf_counter() - t0
    return nb, elapsed


def notebook_to_log(nb):
    lines = []
    for idx, cell in enumerate(nb.cells):
        lines.append(f"===== CELL {idx} ({cell.cell_type}) =====")
        if cell.cell_type != "code":
            continue
        lines.append(f"# execution_count={cell.get('execution_count')}")
        for out in cell.get("outputs", []):
            otype = out.get("output_type")
            if otype == "stream":
                lines.append(f"[{out.get('name')}] " + "".join(out.get("text", [])))
            elif otype == "error":
                lines.append(f"[ERROR] {out.get('ename')}: {out.get('evalue')}")
            elif otype in ("execute_result", "display_data"):
                data = out.get("data", {})
                if "text/plain" in data:
                    lines.append("[text/plain] " + "".join(data["text/plain"])[:2000])
    return "\n".join(lines) + "\n"


def arr_to_float(a):
    a = np.asarray(a)
    if a.dtype == object:
        vals = []
        for x in a.flat:
            try:
                vals.append(float(x))
            except Exception:
                vals.append(np.nan)
        return np.array(vals, dtype=float).reshape(a.shape)
    return a.astype(float)


def compare_arrays(new_path, orig_path):
    new = np.load(new_path, allow_pickle=True)
    orig = np.load(orig_path, allow_pickle=True)
    out = {"shape_new": list(new.shape), "shape_orig": list(orig.shape), "dtype_new": str(new.dtype)}
    if new.shape != orig.shape:
        out["shape_match"] = False
        return out
    out["shape_match"] = True
    nf, of = arr_to_float(new), arr_to_float(orig)
    mask = np.isfinite(nf) & np.isfinite(of)
    if not np.any(mask):
        out.update({"max_abs_diff": None, "rmse": None})
        return out
    diff = nf[mask] - of[mask]
    out["max_abs_diff"] = float(np.max(np.abs(diff)))
    out["rmse"] = float(np.sqrt(np.mean(diff ** 2)))
    out["n_compared"] = int(mask.sum())
    if "Lane" in new_path.name:
        out["lane_match_rate"] = float(np.mean(np.abs(diff) < 1e-6))
    return out


def compare_state_sv(new_path, orig_path):
    new = np.load(new_path, allow_pickle=True)
    orig = np.load(orig_path, allow_pickle=True)
    out = {"shape_new": list(new.shape), "shape_orig": list(orig.shape), "dtype_new": str(new.dtype)}
    if new.shape != orig.shape:
        out["shape_match"] = False
        return out
    out["shape_match"] = True
    all_diffs = []
    frames_total = 0
    frames_equal = 0
    per_car = []
    keys_match = True
    for i in range(new.shape[0]):
        dn, do = new[i], orig[i]
        if not isinstance(dn, dict) or not isinstance(do, dict):
            per_car.append({"car": i, "error": "not a dict"})
            keys_match = False
            continue
        if sorted(dn.keys()) != sorted(do.keys()):
            keys_match = False
        car_info = {"car": i, "keys": sorted(dn.keys())}
        car_diffs = []
        for k in sorted(set(dn.keys()) & set(do.keys())):
            an = np.asarray(dn[k])
            ao = np.asarray(do[k])
            if an.shape != ao.shape:
                car_info[f"{k}_shape_mismatch"] = [list(an.shape), list(ao.shape)]
                continue
            if k == "frames":
                frames_total += an.size
                frames_equal += int(np.sum(an == ao))
                car_info["frames_equal"] = bool(np.array_equal(an, ao))
            fn = an.astype(float)
            fo = ao.astype(float)
            diff = fn - fo
            if diff.size:
                car_diffs.append(diff.ravel())
                all_diffs.append(diff.ravel())
        if car_diffs:
            d = np.concatenate(car_diffs)
            car_info["max_abs_diff"] = float(np.max(np.abs(d)))
            car_info["rmse"] = float(np.sqrt(np.mean(d ** 2)))
        per_car.append(car_info)
    out["keys_match"] = keys_match
    out["per_car"] = per_car
    if all_diffs:
        d = np.concatenate(all_diffs)
        out["max_abs_diff"] = float(np.max(np.abs(d)))
        out["rmse"] = float(np.sqrt(np.mean(d ** 2)))
        out["n_compared"] = int(d.size)
    out["frames_match_rate"] = float(frames_equal / frames_total) if frames_total else None
    return out


def _finite_numeric(a):
    a = np.asarray(a)
    if a.dtype == object:
        return {"n_nan": None, "n_inf": None, "note": "object dtype; checked per-field"}
    af = a.astype(float)
    return {"n_nan": int(np.sum(np.isnan(af))), "n_inf": int(np.sum(np.isinf(af)))}


def _phase_timing_stats(rows, phase):
    vals = np.array([float(r["total_step_ms"]) for r in rows if r["phase"] == phase and r["total_step_ms"] != ""], dtype=float)
    if vals.size == 0:
        return {"n_steps": 0}
    return {
        "n_steps": int(vals.size),
        "total_ms": float(np.sum(vals)),
        "mean_ms": float(np.mean(vals)),
        "p50_ms": float(np.percentile(vals, 50)),
        "p95_ms": float(np.percentile(vals, 95)),
        "p99_ms": float(np.percentile(vals, 99)),
        "max_ms": float(np.max(vals)),
        "min_ms": float(np.min(vals)),
    }


def analyze_run(run_dir, workdir):
    outputs = run_dir / "outputs"
    figures = run_dir / "figures"
    figures.mkdir(exist_ok=True)

    npy = {name: np.load(outputs / name, allow_pickle=True) for name in NPY_NAMES}
    diag = {}
    pkl_path = outputs / "diagnostics_archive.pkl"
    if pkl_path.exists():
        import pickle
        with open(pkl_path, "rb") as f:
            diag = pickle.load(f)

    checks = {}
    checks["npy_files_present"] = all((outputs / n).exists() for n in NPY_NAMES)
    t = arr_to_float(npy["t.npy"])
    expected_t = np.linspace(0.0, TS * (K_N - 1), K_N)
    checks["time_array_ok"] = bool(t.shape == (K_N,) and np.allclose(t, expected_t, atol=1e-12))
    checks["time_start_end"] = [float(t[0]), float(t[-1])]
    checks["state_ev_shape"] = list(npy["State_EV_LOC.npy"].shape)
    checks["state_sv_shape"] = list(npy["State_SV.npy"].shape)
    checks["ref_speed_ev_shape"] = list(npy["Ref_Speed_EV.npy"].shape)
    checks["ref_lane_ev_shape"] = list(npy["Ref_Lane_EV.npy"].shape)
    checks["state_shapes_ok"] = bool(
        npy["State_EV_LOC.npy"].shape == (8, K_N)
        and npy["State_SV.npy"].shape == (7,)
        and npy["Ref_Speed_EV.npy"].shape == (K_N,)
        and npy["Ref_Lane_EV.npy"].shape == (K_N,)
    )

    finite_report = {}
    for name in NPY_NAMES:
        if name == "t.npy":
            continue
        if name == "State_SV.npy":
            arr = npy[name]
            bad = 0
            total = 0
            for d in arr:
                if isinstance(d, dict):
                    for k, v in d.items():
                        a = np.asarray(v)
                        if a.dtype.kind in "fiu":
                            total += a.size
                            bad += int(np.sum(~np.isfinite(a.astype(float))))
            finite_report[name] = {"n_nan_inf": bad, "n_numeric": total}
        else:
            a = arr_to_float(npy[name])
            finite_report[name] = {
                "n_nan": int(np.sum(np.isnan(a))),
                "n_inf": int(np.sum(np.isinf(a))),
            }
    checks["finite_report"] = finite_report
    checks["all_outputs_finite"] = all(
        (v.get("n_nan", 0) == 0 and v.get("n_inf", 0) == 0 and v.get("n_nan_inf", 0) == 0)
        for v in finite_report.values()
    )

    # ---- Time alignment and diagnostics checks ----
    align = {}
    # True trajectories V0..V6
    true_info = {}
    true_ok = True
    for idx, name in enumerate(ID_FILES):
        key = f"V{idx}"
        d = diag.get(key)
        if not isinstance(d, dict):
            true_ok = False
            true_info[key] = None
            continue
        lens = {k: len(np.asarray(v).ravel()) if k != "traveledDistance" else None for k, v in d.items()}
        fields_ok = all(
            len(np.asarray(d[k])) == K_N for k in ("x", "y", "vx", "vy", "ax", "ay", "frames")
        )
        true_info[key] = {
            "source_file": name,
            "lengths": lens,
            "lengths_ok": bool(fields_ok),
            "frames_start_end": [int(np.asarray(d["frames"])[0]), int(np.asarray(d["frames"])[-1])],
        }
        true_ok = true_ok and fields_ok
    align["true_trajectories"] = true_info
    align["true_trajectories_length_ok"] = bool(true_ok)

    # Noise covariance / RNG
    R = diag.get("R")
    miuR = diag.get("miuR")
    align["noise"] = {
        "R_shape": list(np.asarray(R).shape) if R is not None else None,
        "R": np.asarray(R).tolist() if R is not None else None,
        "miuR": np.asarray(miuR).tolist() if miuR is not None else None,
        "R_is_diag_1e-5": bool(
            R is not None and np.allclose(np.asarray(R, dtype=float), np.diag([1e-5, 1e-5, 1e-5]))
        ),
    }

    # Noisy observations Y
    Y = diag.get("Y")
    Y_ok = False
    Y_info = {"length": len(Y) if Y is not None else None}
    if Y is not None:
        Y_ok = len(Y) == K_N
        entries_per_step = set()
        all_shape3 = True
        first7_shape3 = True
        for k in range(len(Y)):
            entries_per_step.add(len(Y[k]))
            for i in range(len(Y[k])):
                if np.asarray(Y[k][i]).shape != (3,):
                    all_shape3 = False
                if i < 7 and np.asarray(Y[k][i]).shape != (3,):
                    first7_shape3 = False
        Y_ok = Y_ok and all_shape3
        Y_info["entries_per_step"] = sorted(entries_per_step)
        Y_info["all_entries_shape3"] = bool(all_shape3)
        Y_info["first7_shape3"] = bool(first7_shape3)
        Y_info["note"] = (
            "Cell 16/18 对 Y[k] 原地 append(Y_EV[k])，因此每步 Y[k] 含 8 项："
            "前 7 项为 7 辆 SV 观测，第 8 项为虚拟 EV 观测；原 Notebook 行为，未修改。"
        )
        # noise residual for k=1..27 using first 7 SV entries
        res = []
        try:
            for k in range(1, K_N):
                for i in range(7):
                    key = f"V{i}"
                    d = diag[key]
                    truth = np.array([d["x"][k], d["vx"][k], d["y"][k]], dtype=float)
                    res.append(np.asarray(Y[k][i], dtype=float) - truth)
            res = np.array(res)
            Y_info["noise_residual_k1_27"] = {
                "n": int(res.size),
                "max_abs": float(np.max(np.abs(res))),
                "std": float(np.std(res)),
                "mean": float(np.mean(res)),
            }
        except Exception as exc:
            Y_info["noise_residual_error"] = f"{type(exc).__name__}: {exc}"
    align["observations_Y"] = Y_info

    # Predictions X_Pre (7 SVs)
    X_Pre = diag.get("X_Pre")
    xpre_info = {"length": len(X_Pre) if X_Pre is not None else None}
    xpre_ok = X_Pre is not None and len(X_Pre) == K_N
    xpre_shapes = set()
    if X_Pre is not None:
        for k in range(len(X_Pre)):
            if len(X_Pre[k]) != 7:
                xpre_ok = False
                continue
            for i in range(7):
                arr = X_Pre[k][i]
                if arr is None:
                    continue
                sh = tuple(np.asarray(arr).shape)
                xpre_shapes.add(sh)
                if sh[1] != N_HORIZON + 1:
                    xpre_ok = False
    xpre_info["shapes"] = sorted([list(s) for s in xpre_shapes])
    xpre_info["ok"] = bool(xpre_ok)
    align["predictions_X_Pre"] = xpre_info

    # Predictions X_Pre_EV
    X_Pre_EV = diag.get("X_Pre_EV")
    xpre_ev_info = {"length": len(X_Pre_EV) if X_Pre_EV is not None else None}
    xpre_ev_ok = X_Pre_EV is not None and len(X_Pre_EV) == K_N
    ev_shapes = set()
    if X_Pre_EV is not None:
        for arr in X_Pre_EV:
            sh = tuple(np.asarray(arr).shape)
            ev_shapes.add(sh)
            if sh[1] != N_HORIZON + 1:
                xpre_ev_ok = False
    xpre_ev_info["shapes"] = sorted([list(s) for s in ev_shapes])
    xpre_ev_info["ok"] = bool(xpre_ev_ok)
    align["predictions_X_Pre_EV"] = xpre_ev_info

    # Virtual EV state lists
    X_State_EV_LOC = diag.get("X_State_EV_LOC")
    X_State_EV_GLO = diag.get("X_State_EV_GLO")
    ev_loc_info = {
        "length": len(X_State_EV_LOC) if X_State_EV_LOC is not None else None,
        "note": "Cell 16 appends step 0 and 1, Cell 18 appends 27 states -> 29 entries; State_EV_LOC output uses first 28",
    }
    if X_State_EV_LOC is not None:
        loc_arr = np.array([np.asarray(x, dtype=float) for x in X_State_EV_LOC]).T
        ev_loc_info["stacked_shape"] = list(loc_arr.shape)
        if loc_arr.shape[1] >= K_N:
            diff = loc_arr[:, :K_N] - arr_to_float(npy["State_EV_LOC.npy"])
            ev_loc_info["max_abs_diff_vs_State_EV_LOC"] = float(np.max(np.abs(diff)))
            ev_loc_info["aligned_with_output"] = bool(np.allclose(loc_arr[:, :K_N], arr_to_float(npy["State_EV_LOC.npy"]), atol=1e-12))
        ev_loc_info["ok"] = bool(len(X_State_EV_LOC) == K_N + 1)
    align["virtual_ev_local"] = ev_loc_info

    ev_glo_info = {"length": len(X_State_EV_GLO) if X_State_EV_GLO is not None else None}
    if X_State_EV_GLO is not None:
        glo_arr = np.array([np.asarray(x, dtype=float) for x in X_State_EV_GLO]).T
        ev_glo_info["stacked_shape"] = list(glo_arr.shape)
        ev_glo_info["ok"] = bool(len(X_State_EV_GLO) == K_N + 1)
    align["virtual_ev_global"] = ev_glo_info

    # X_State (7 SVs)
    X_State = diag.get("X_State")
    xs_info = {"length": len(X_State) if X_State is not None else None}
    xs_ok = X_State is not None and len(X_State) == K_N
    if X_State is not None:
        for k in range(len(X_State)):
            if len(X_State[k]) != 7:
                xs_ok = False
                break
            for i in range(7):
                if np.asarray(X_State[k][i]).shape != (6,):
                    xs_ok = False
        xs_info["all_steps_7_cars_shape6"] = bool(xs_ok)
    align["estimated_X_State"] = xs_info

    # Trajectory_EV_LOC
    Traj = diag.get("Trajectory_EV_LOC")
    traj_info = {"length": len(Traj) if Traj is not None else None}
    traj_ok = Traj is not None and len(Traj) == K_N
    if Traj is not None:
        shapes = sorted({tuple(np.asarray(a).shape) for a in Traj})
        traj_info["shapes"] = [list(s) for s in shapes]
        traj_ok = traj_ok and all(s[1] == N_HORIZON + 1 for s in shapes)
    traj_info["ok"] = bool(traj_ok)
    align["trajectory_ev_local"] = traj_info

    # Experiment parameters
    params = {}
    for key in ("K_N", "Ts", "N", "N_Car", "epsilon", "index_EV"):
        v = diag.get(key)
        params[key] = v.item() if isinstance(v, np.generic) else v
    params_ok = (
        params.get("K_N") == 28
        and abs(float(params.get("Ts", 0)) - 0.32) < 1e-12
        and params.get("N") == 25
        and params.get("index_EV") == 7
        and abs(float(params.get("epsilon", -1)) - 0.1) < 1e-12
    )
    align["experiment_parameters"] = params
    align["experiment_parameters_ok"] = bool(params_ok)

    # Time index alignment summary
    align["time_alignment"] = {
        "t_len": int(t.shape[0]),
        "true_trajectory_len": K_N,
        "Y_len": Y_info.get("length"),
        "X_Pre_len": xpre_info.get("length"),
        "X_Pre_EV_len": xpre_ev_info.get("length"),
        "State_EV_LOC_cols": list(npy["State_EV_LOC.npy"].shape)[1],
        "horizon_steps": N_HORIZON + 1,
        "aligned": bool(
            t.shape[0] == K_N
            and true_ok
            and Y_info.get("length") == K_N
            and xpre_ok
            and xpre_ev_ok
            and npy["State_EV_LOC.npy"].shape == (8, K_N)
        ),
    }
    checks["time_alignment"] = align

    # Solver status aggregation
    solver_rows = []
    with open(run_dir / "solver_status.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            solver_rows.append(row)
    by_phase_source_status = {}
    status_counts = {}
    source_counts = {}
    phase_counts = {}
    failures = []
    n_exceptions = 0
    for row in solver_rows:
        ph = row.get("phase", "") or "UNKNOWN"
        src = row.get("source", "") or "UNKNOWN"
        st = row.get("return_status", "") or "UNKNOWN"
        phase_counts[ph] = phase_counts.get(ph, 0) + 1
        status_counts[st] = status_counts.get(st, 0) + 1
        source_counts[src] = source_counts.get(src, 0) + 1
        key = f"{ph}|{src}|{st}"
        by_phase_source_status[key] = by_phase_source_status.get(key, 0) + 1
        ok = str(row.get("success", "")).lower() in ("true", "1")
        if not ok or st != "Solve_Succeeded":
            failures.append({
                "call_index": row.get("call_index"),
                "phase": ph,
                "step_k": row.get("step_k"),
                "source": src,
                "return_status": st,
                "success": row.get("success"),
                "error": row.get("error"),
            })
        if row.get("error"):
            n_exceptions += 1
    solver_summary = {
        "total_calls": len(solver_rows),
        "success_count": sum(1 for r in solver_rows if str(r.get("success", "")).lower() in ("true", "1")),
        "n_failures": len(failures),
        "n_exceptions": n_exceptions,
        "phase_counts": phase_counts,
        "source_counts": source_counts,
        "status_counts": status_counts,
        "by_phase_source_status": by_phase_source_status,
        "failure_phase_source_status": {},
        "failures": failures[:100],
    }
    for f in failures:
        key = f"{f['phase']}|{f['source']}|{f['return_status']}"
        solver_summary["failure_phase_source_status"][key] = (
            solver_summary["failure_phase_source_status"].get(key, 0) + 1
        )

    # Timing stats per phase
    timing_rows = []
    with open(run_dir / "timing.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            timing_rows.append(row)
    timing_summary = {"phases": {}, "n_rows": len(timing_rows)}
    for phase in PHASES:
        timing_summary["phases"][phase] = _phase_timing_stats(timing_rows, phase)
    timing_summary["all_phases_27_steps"] = all(
        timing_summary["phases"][p].get("n_steps") == STEP_K for p in PHASES
    )

    # Compare with original tracked npy
    comparison = {}
    for name in NPY_NAMES:
        if name == "State_SV.npy":
            comparison[name] = compare_state_sv(outputs / name, SRC / name)
        else:
            comparison[name] = compare_arrays(outputs / name, SRC / name)
    comparison_summary = {
        "per_file": comparison,
        "lane_match_rate_ev": comparison["Ref_Lane_EV.npy"].get("lane_match_rate"),
        "state_sv_frames_match_rate": comparison["State_SV.npy"].get("frames_match_rate"),
    }

    hook_meta = {}
    if (run_dir / "hook_meta.json").exists():
        hook_meta = json.loads((run_dir / "hook_meta.json").read_text())

    result = {
        "checks": checks,
        "solver": solver_summary,
        "timing": timing_summary,
        "comparison_original": comparison_summary,
        "hook_meta": hook_meta,
    }
    return result, diag


def make_figures(run_dir, result, diag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = run_dir / "figures"
    figures.mkdir(exist_ok=True)
    outputs = run_dir / "outputs"
    t = arr_to_float(np.load(outputs / "t.npy", allow_pickle=True))
    t_pred = np.arange(N_HORIZON + 1) * TS

    # 1) Trajectory alignment figure (true SVs + virtual EV + predictions)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown", "tab:pink"]
    for i in range(7):
        d = diag.get(f"V{i}")
        if isinstance(d, dict):
            ax.plot(np.asarray(d["x"], dtype=float), np.asarray(d["y"], dtype=float),
                    color=colors[i], label=f"V{i} true", linewidth=1.5)
    ev_glo = diag.get("X_State_EV_GLO")
    if ev_glo is not None:
        arr = np.array([np.asarray(x, dtype=float) for x in ev_glo]).T
        ax.plot(arr[0, :K_N], arr[3, :K_N], "k--", linewidth=2.5, label="EV global (planned)")
    xpre_ev = diag.get("X_Pre_EV")
    if xpre_ev is not None and len(xpre_ev) > 0:
        p0 = np.asarray(xpre_ev[0], dtype=float)
        ax.plot(p0[0], p0[3], "c-", linewidth=2, label="EV pred k=0")
        if len(xpre_ev) > 10:
            p1 = np.asarray(xpre_ev[10], dtype=float)
            ax.plot(p1[0], p1[3], "c:", linewidth=1.5, label="EV pred k=10")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title("CASE 4 global trajectories (HighD offline validation)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    if isinstance(diag.get("V5"), dict):
        d5 = diag["V5"]
        ax.plot(t, np.asarray(d5["x"], dtype=float), "k-", label="V5 true x (ID458)")
    if ev_glo is not None:
        ax.plot(t, arr[0, :K_N], "b--", label="EV global x (planned)")
    if xpre_ev is not None and len(xpre_ev) > 0:
        p0 = np.asarray(xpre_ev[0], dtype=float)
        ax.plot(t[0] + t_pred, p0[0], "c-", label="EV pred horizon k=0")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("X [m]")
    ax.set_title("Time-index alignment (t = 0..8.64 s, Ts = 0.32 s)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "trajectory_alignment.png", dpi=120)
    plt.close(fig)

    # 2) Reference speed / lane comparison
    ref_speed = arr_to_float(np.load(outputs / "Ref_Speed_EV.npy", allow_pickle=True))
    ref_lane = arr_to_float(np.load(outputs / "Ref_Lane_EV.npy", allow_pickle=True))
    orig_speed = arr_to_float(np.load(SRC / "Ref_Speed_EV.npy", allow_pickle=True))
    orig_lane = arr_to_float(np.load(SRC / "Ref_Lane_EV.npy", allow_pickle=True))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(t, ref_speed, "b-", label="Ref_Speed_EV (G0)")
    axes[0].plot(t, orig_speed, "r--", label="Ref_Speed_EV (orig baseline)")
    if isinstance(diag.get("V5"), dict):
        axes[0].plot(t, np.asarray(diag["V5"]["vx"], dtype=float), "k:", label="V5 true vx")
    axes[0].set_ylabel("Speed [m/s]")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title("CASE 4 reference speed / lane alignment")
    axes[1].plot(t, ref_lane, "b-", label="Ref_Lane_EV (G0)")
    axes[1].plot(t, orig_lane, "r--", label="Ref_Lane_EV (orig baseline)")
    if isinstance(diag.get("V5"), dict):
        axes[1].plot(t, np.asarray(diag["V5"]["y"], dtype=float), "k:", label="V5 true y")
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel("Lane center / y [m]")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "reference_speed_lane.png", dpi=120)
    plt.close(fig)

    # 3) Two-phase timing histograms
    with open(run_dir / "timing.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, phase, color, title in [
        (axes[0], "prediction_6_1", "tab:blue", "6.1 IAIMM-KF prediction (27 steps)"),
        (axes[1], "mpc_6_2", "tab:orange", "6.2 MPC planning (27 steps)"),
    ]:
        vals = np.array([float(r["total_step_ms"]) for r in rows if r["phase"] == phase and r["total_step_ms"] != ""])
        if vals.size:
            ax.hist(vals, bins=12, color=color, alpha=0.85)
            ax.axvline(np.mean(vals), color="k", linestyle="--", linewidth=1, label=f"mean={np.mean(vals):.1f} ms")
            ax.axvline(np.percentile(vals, 95), color="r", linestyle=":", linewidth=1, label=f"P95={np.percentile(vals, 95):.1f} ms")
            ax.legend(fontsize=8)
        ax.set_xlabel("Per-step wall time [ms]")
        ax.set_ylabel("Count")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "timing_histogram.png", dpi=120)
    plt.close(fig)

    # 4) Original baseline comparison figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    new_loc = arr_to_float(np.load(outputs / "State_EV_LOC.npy", allow_pickle=True))
    orig_loc = arr_to_float(np.load(SRC / "State_EV_LOC.npy", allow_pickle=True))
    axes[0, 0].plot(t, new_loc[0], "b-", label="G0 x")
    axes[0, 0].plot(t, orig_loc[0], "r--", label="orig x")
    axes[0, 0].set_title("State_EV_LOC x [m]")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 1].plot(t, new_loc[1], "b-", label="G0 y")
    axes[0, 1].plot(t, orig_loc[1], "r--", label="orig y")
    axes[0, 1].set_title("State_EV_LOC y [m]")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)
    axes[1, 0].plot(t, ref_speed, "b-", label="G0")
    axes[1, 0].plot(t, orig_speed, "r--", label="orig")
    axes[1, 0].set_title("Ref_Speed_EV [m/s]")
    axes[1, 0].set_xlabel("t [s]")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 1].plot(t, ref_lane, "b-", label="G0")
    axes[1, 1].plot(t, orig_lane, "r--", label="orig")
    axes[1, 1].set_title("Ref_Lane_EV [m]")
    axes[1, 1].set_xlabel("t [s]")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "comparison_original.png", dpi=120)
    plt.close(fig)


def write_summary(run_dir, run_id, seed, manifest, result):
    if "checks" not in result:
        lines = [
            f"# G0 CASE 4 复现运行摘要：{run_id}",
            "",
            f"- 运行 ID：`{run_id}`",
            f"- 随机种子：`{seed if seed is not None else '未设置'}`",
            f"- 运行失败：`{manifest.get('error')}`",
            f"- Notebook 异常输出：`{manifest.get('notebook_error_outputs')}`",
            "",
        ]
        (run_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
        return
    checks = result["checks"]
    align = checks["time_alignment"]
    solver = result["solver"]
    timing = result["timing"]
    comp = result["comparison_original"]
    lines = []
    lines.append(f"# G0 CASE 4 复现运行摘要：{run_id}")
    lines.append("")
    lines.append(f"- 运行 ID：`{run_id}`")
    lines.append(f"- 随机种子：`{seed if seed is not None else '未设置（Run A 原样运行）'}`")
    lines.append(f"- 开始时间：`{manifest['start_time']}`")
    lines.append(f"- 结束时间：`{manifest['end_time']}`")
    lines.append(f"- 运行总耗时：`{manifest['total_wall_seconds']:.3f} s`")
    lines.append(f"- 解释器：`{manifest['environment']['python']}`")
    lines.append(f"- 线性求解器：`{manifest['linear_solver']}`")
    lines.append("")
    lines.append("## 完整性检查")
    lines.append("")
    lines.append(f"- 25 个 Notebook 单元全部无异常执行：`{manifest['notebook_cells_executed_ok']}`")
    lines.append(f"- 时间数组 0..8.64 s、长度 28：`{checks['time_array_ok']}`")
    lines.append(f"- State_EV_LOC 形状 `{checks['state_ev_shape']}`，State_SV 形状 `{checks['state_sv_shape']}`")
    lines.append(f"- Ref_Speed_EV 形状 `{checks['ref_speed_ev_shape']}`，Ref_Lane_EV 形状 `{checks['ref_lane_ev_shape']}`")
    lines.append(f"- 全部输出有限（无 NaN/Inf）：`{checks['all_outputs_finite']}`")
    lines.append(f"- `Movie.mp4` 生成：`{manifest.get('movie', {}).get('exists')}`（{manifest.get('movie', {}).get('size_bytes', 'NA')} bytes）")
    lines.append(f"- 原始 `.py` / `.ipynb` 运行后 SHA256 未变：`{manifest.get('workdir_code_unchanged')}`")
    lines.append("")
    lines.append("## 输入校验与时间对齐")
    lines.append("")
    iv = manifest.get("input_validation", {})
    lines.append(f"- 7 个 HighD 输入文件全部存在、可读、长度 28：`{iv.get('all_valid')}`")
    for name, info in iv.get("files", {}).items():
        lines.append(f"  - `{name}`：长度/有限 `{info.get('lengths_ok')}/{info.get('finite_ok')}`，SHA256 `{info.get('sha256', 'NA')}`")
    lines.append(f"- 真实轨迹 V0..V6 长度 28：`{align['true_trajectories_length_ok']}`")
    lines.append(f"- 加噪观测 Y 长度 `{align['observations_Y'].get('length')}`，每步条目数 `{align['observations_Y'].get('entries_per_step')}`，全部为 3 维：`{align['observations_Y'].get('all_entries_shape3')}`（Cell 16/18 原地追加虚拟 EV 观测，每步共 8 项）")
    lines.append(f"- 观测噪声协方差 R：`{align['noise'].get('R')}`，diag=1e-5：`{align['noise'].get('R_is_diag_1e-5')}`")
    lines.append(f"- 观测噪声残差（k=1..27）：`{json.dumps(align['observations_Y'].get('noise_residual_k1_27', {}), ensure_ascii=False)}`")
    lines.append(f"- 预测轨迹 X_Pre 长度 `{align['predictions_X_Pre'].get('length')}`，形状 `{align['predictions_X_Pre'].get('shapes')}`，对齐：`{align['predictions_X_Pre'].get('ok')}`")
    lines.append(f"- 预测轨迹 X_Pre_EV 长度 `{align['predictions_X_Pre_EV'].get('length')}`，形状 `{align['predictions_X_Pre_EV'].get('shapes')}`，对齐：`{align['predictions_X_Pre_EV'].get('ok')}`")
    lines.append(f"- 虚拟自车本地状态列表 X_State_EV_LOC 长度 `{align['virtual_ev_local'].get('length')}`（含 29 项，输出取前 28 列），与 State_EV_LOC 一致：`{align['virtual_ev_local'].get('aligned_with_output')}`")
    lines.append(f"- 实验参数：`{json.dumps(align.get('experiment_parameters', {}), ensure_ascii=False)}`，校验通过：`{align.get('experiment_parameters_ok')}`")
    lines.append(f"- 时间对齐总判定：`{align['time_alignment'].get('aligned')}`")
    lines.append(f"- 初始 RNG 状态摘要：`{json.dumps(result.get('hook_meta', {}).get('rng_before', {}), ensure_ascii=False)}`")
    lines.append(f"- 结束 RNG 状态摘要：`{json.dumps(result.get('hook_meta', {}).get('rng_after', {}), ensure_ascii=False)}`")
    lines.append("")
    lines.append("## IPOPT 求解状态（按 phase / source / return_status 聚合）")
    lines.append("")
    lines.append(f"- 总调用次数：`{solver['total_calls']}`，成功数：`{solver['success_count']}`，非成功数：`{solver['n_failures']}`，异常数：`{solver['n_exceptions']}`")
    lines.append(f"- 按阶段调用次数：`{json.dumps(solver['phase_counts'], ensure_ascii=False)}`")
    lines.append(f"- 按来源调用次数：`{json.dumps(solver['source_counts'], ensure_ascii=False)}`")
    lines.append(f"- 按状态分布：`{json.dumps(solver['status_counts'], ensure_ascii=False)}`")
    lines.append("")
    lines.append("| phase | source | return_status | 次数 |")
    lines.append("|---|---|---|---:|")
    for key, cnt in sorted(solver["by_phase_source_status"].items()):
        ph, src, st = key.split("|", 2)
        lines.append(f"| {ph} | {src} | {st} | {cnt} |")
    lines.append("")
    if solver["failures"]:
        lines.append(f"- 非成功调用（前 100 条）：`{json.dumps(solver['failures'], ensure_ascii=False)}`")
    lines.append("")
    lines.append("## 两阶段每步耗时统计（ms）")
    lines.append("")
    lines.append("| phase | 步数 | 总耗时 | 均值 | P50 | P95 | P99 | Max | Min |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for phase in PHASES:
        st = timing["phases"][phase]
        if st.get("n_steps", 0) == 0:
            lines.append(f"| {phase} | 0 | - | - | - | - | - | - | - |")
            continue
        lines.append(
            f"| {phase} | {st['n_steps']} | {st['total_ms']:.3f} | {st['mean_ms']:.3f} | "
            f"{st['p50_ms']:.3f} | {st['p95_ms']:.3f} | {st['p99_ms']:.3f} | "
            f"{st['max_ms']:.3f} | {st['min_ms']:.3f} |"
        )
    lines.append("")
    lines.append(f"- 两阶段各 27 步均记录：`{timing.get('all_phases_27_steps')}`")
    lines.append("")
    lines.append("## 与原始 `.npy` 基线对照")
    lines.append("")
    lines.append("| 文件 | 形状匹配 | MaxAbsDiff | RMSE | 车道/帧匹配率 |")
    lines.append("|---|---|---:|---:|---:|")
    for name, c in comp["per_file"].items():
        rate = c.get("lane_match_rate", c.get("frames_match_rate", "-"))
        lines.append(
            f"| {name} | {c.get('shape_match')} | {c.get('max_abs_diff', 'NA')} | "
            f"{c.get('rmse', 'NA')} | {rate} |"
        )
    lines.append("")
    lines.append("## 产物")
    lines.append("")
    lines.append("- `outputs/`：5 个 `.npy` 与 `diagnostics_archive.pkl`（未提交 Git）")
    lines.append("- `figures/`：对齐图、参考速度/车道对照图、两阶段耗时直方图、原始基线对照图与 `Movie.mp4`（未提交 Git）")
    lines.append("- `solver_status.csv`、`timing.csv`、`manifest.json`、`executed_notebook.ipynb`、`execution.log`")
    lines.append("")
    lines.append("> 说明：HighD 数据仅用于原始方法在真实交通轨迹上的离线预测与规划验证，不代表半挂卡车实车验证。")
    lines.append("")
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def package_versions():
    import importlib
    vers = {}
    for mod in ["numpy", "scipy", "matplotlib", "casadi", "skimage", "nbclient", "nbconvert", "ipykernel"]:
        try:
            m = importlib.import_module(mod)
            vers[mod] = getattr(m, "__version__", "?")
        except Exception as exc:
            vers[mod] = f"ERR:{exc}"
    return vers


def run_one(run_id, seed, input_validation):
    run_dir = CASE_DIR / run_id
    workdir = run_dir / "workdir"
    outputs_dir = run_dir / "outputs"
    figures_dir = run_dir / "figures"

    if run_dir.exists():
        shutil.rmtree(run_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    copy_workdir(SRC, workdir)

    # Verify copied source files are byte-identical
    source_hashes = []
    all_copy_ok = True
    for item in sorted(SRC.iterdir()):
        if item.name in SRC_EXCLUDE_DIRS or item.is_dir():
            continue
        copied = workdir / item.name
        h_src = sha256_file(item)
        h_copy = sha256_file(copied)
        ok = h_src == h_copy
        all_copy_ok = all_copy_ok and ok
        source_hashes.append(f"{'OK' if ok else 'MISMATCH'}  {h_copy}  {item.name}  (orig {h_src})")
    (run_dir / "source_hashes.txt").write_text("\n".join(source_hashes) + "\n", encoding="utf-8")

    # Remove stale generated outputs from the isolated copy so we verify fresh generation.
    removed_stale = []
    for name in STALE_OUTPUTS:
        p = workdir / name
        if p.exists():
            p.unlink()
            removed_stale.append(name)

    # Environment snapshot
    env_snapshot = CASE_DIR / "environment.txt"
    if not env_snapshot.exists():
        case1_env = REPRO / "CASE_1" / "environment.txt"
        if case1_env.exists():
            shutil.copy2(case1_env, env_snapshot)
    if env_snapshot.exists():
        shutil.copy2(env_snapshot, run_dir / "environment.txt")

    start_time = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    t_start = time.perf_counter()
    setup_code = build_setup_code(run_dir, workdir, seed)
    nb = None
    error_info = None
    notebook_ok = False
    try:
        nb, nb_elapsed = execute_notebook(workdir, run_dir, setup_code)
        notebook_ok = True
    except Exception as exc:
        error_info = f"{type(exc).__name__}: {exc}"
        nb_elapsed = time.perf_counter() - t_start
        traceback.print_exc()
    total_wall = time.perf_counter() - t_start
    end_time = dt.datetime.now().astimezone().isoformat(timespec="seconds")

    if nb is not None:
        import nbformat
        nbformat.write(nb, run_dir / "executed_notebook.ipynb")
        (run_dir / "execution.log").write_text(notebook_to_log(nb), encoding="utf-8")
        errs = []
        for idx, c in enumerate(nb.cells):
            for out in c.get("outputs", []):
                if out.get("output_type") == "error":
                    errs.append({"cell": idx, "ename": out.get("ename"), "evalue": out.get("evalue")})
        notebook_ok = notebook_ok and len(errs) == 0
    else:
        errs = []

    # Verify original .py/.ipynb in workdir unchanged
    workdir_code_unchanged = True
    for item in sorted(SRC.iterdir()):
        if item.is_file() and item.suffix in (".py", ".ipynb"):
            if sha256_file(item) != sha256_file(workdir / item.name):
                workdir_code_unchanged = False

    # Copy generated npy and movie
    for name in NPY_NAMES:
        p = workdir / name
        if p.exists():
            shutil.copy2(p, outputs_dir / name)
    movie_src = workdir / "Movie.mp4"
    movie_info = {"exists": movie_src.exists()}
    if movie_src.exists():
        shutil.copy2(movie_src, figures_dir / "Movie.mp4")
        movie_info["size_bytes"] = movie_src.stat().st_size
        movie_info["sha256"] = sha256_file(movie_src)

    # Analyze
    result = {}
    diag = {}
    if outputs_dir.joinpath("diagnostics_archive.pkl").exists() and all((outputs_dir / n).exists() for n in NPY_NAMES):
        result, diag = analyze_run(run_dir, workdir)
        make_figures(run_dir, result, diag)
    else:
        result = {"error": "missing outputs for analysis"}

    manifest = {
        "run_id": run_id,
        "repo": "Claude-Samson/interaction-safety-aware-motion-planning",
        "branch": git("branch", "--show-current"),
        "head_sha": git("rev-parse", "HEAD"),
        "original_algorithm_baseline_sha": "3c72e0248cc16d40960692e456d3d5a30eeeb977",
        "notebook_sha256": sha256_file(SRC / "main.ipynb"),
        "source_files_sha256": {
            p.name: sha256_file(p) for p in sorted(SRC.iterdir())
            if p.is_file() and p.suffix in (".py", ".mat", ".npy", ".ipynb")
        },
        "copy_verified_byte_identical": all_copy_ok,
        "stale_outputs_removed_from_workdir": removed_stale,
        "workdir_code_unchanged": workdir_code_unchanged,
        "input_validation": input_validation,
        "environment": {
            "os": platform.platform(),
            "cpu": platform.processor(),
            "python": sys.version.split()[0],
            "python_executable": sys.executable,
            "packages": package_versions(),
        },
        "linear_solver": "mumps (ma57 option removed per README fallback; IPOPT 3.14.19 default MUMPS 5.8.2)",
        "experiment_params": {
            "Ts": TS, "N": N_HORIZON, "K_N": K_N, "loop_updates": STEP_K,
            "N_Car_SV": 7, "index_EV": 7, "N_M": 7, "N_M_EV": 3,
            "epsilon": 0.1, "K_sampling": 30,
        },
        "random_seed": seed,
        "random_seed_traceable": seed is not None,
        "hook_meta": result.get("hook_meta", {}),
        "start_time": start_time,
        "end_time": end_time,
        "total_wall_seconds": total_wall,
        "notebook_execution_seconds": nb_elapsed,
        "notebook_cells_executed_ok": bool(notebook_ok and nb is not None and len(nb.cells) == 25),
        "notebook_error_outputs": errs if nb is not None else [],
        "error": error_info,
        "outputs": {
            name: {"path": f"outputs/{name}", "sha256": sha256_file(outputs_dir / name)}
            for name in NPY_NAMES if (outputs_dir / name).exists()
        },
        "movie": movie_info,
        "result": result,
        "passed": bool(
            notebook_ok and nb is not None and len(nb.cells) == 25
            and all_copy_ok and workdir_code_unchanged
            and result.get("checks", {}).get("all_outputs_finite")
            and result.get("checks", {}).get("time_array_ok")
            and result.get("checks", {}).get("state_shapes_ok")
            and result.get("checks", {}).get("time_alignment", {}).get("time_alignment", {}).get("aligned")
            and result.get("checks", {}).get("time_alignment", {}).get("experiment_parameters_ok")
            and result.get("checks", {}).get("time_alignment", {}).get("noise", {}).get("R_is_diag_1e-5")
            and result.get("solver", {}).get("total_calls", 0) > 0
            and result.get("solver", {}).get("n_exceptions", 1) == 0
            and result.get("timing", {}).get("all_phases_27_steps")
            and result.get("hook_meta", {}).get("hook_errors") == []
            and movie_info.get("exists")
        ),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    if result:
        write_summary(run_dir, run_id, seed, manifest, result)

    print(json.dumps({
        "run_id": run_id,
        "passed": manifest["passed"],
        "notebook_ok": manifest["notebook_cells_executed_ok"],
        "total_wall_seconds": total_wall,
        "solver": {k: result.get("solver", {}).get(k) for k in ("total_calls", "status_counts", "phase_counts", "n_failures")},
        "timing": result.get("timing", {}),
    }, indent=2, ensure_ascii=False, default=str))
    return manifest


def _array_bitwise_equal(a, b):
    if a.shape != b.shape:
        return False
    if a.dtype == object:
        if a.shape != b.shape:
            return False
        for x, y in zip(a.ravel(), b.ravel()):
            if isinstance(x, dict) and isinstance(y, dict):
                if sorted(x.keys()) != sorted(y.keys()):
                    return False
                for k in x:
                    ax, ay = np.asarray(x[k]), np.asarray(y[k])
                    if ax.shape != ay.shape or not np.array_equal(ax, ay):
                        return False
            else:
                if x != y:
                    return False
        return True
    if a.dtype.kind in "fc":
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def aggregate_runs():
    run_ids = ["run_A_author_original", "run_B_seed42_r1", "run_B_seed42_r2"]
    runs = {}
    for rid in run_ids:
        mp = CASE_DIR / rid / "manifest.json"
        if not mp.exists():
            runs[rid] = {"error": "manifest missing"}
            continue
        m = json.loads(mp.read_text(encoding="utf-8"))
        res = m.get("result", {})
        runs[rid] = {
            "manifest": {
                "passed": m.get("passed"),
                "seed": m.get("random_seed"),
                "notebook_ok": m.get("notebook_cells_executed_ok"),
                "total_wall_seconds": m.get("total_wall_seconds"),
                "notebook_execution_seconds": m.get("notebook_execution_seconds"),
                "linear_solver": m.get("linear_solver"),
                "workdir_code_unchanged": m.get("workdir_code_unchanged"),
                "movie": m.get("movie"),
                "hook_meta": m.get("hook_meta"),
                "outputs": m.get("outputs"),
            },
            "checks": res.get("checks"),
            "solver": res.get("solver"),
            "timing": res.get("timing"),
            "comparison_original": res.get("comparison_original"),
        }

    # Bitwise comparison B1 vs B2
    b1_dir = CASE_DIR / "run_B_seed42_r1"
    b2_dir = CASE_DIR / "run_B_seed42_r2"
    b1_vs_b2 = {"files": {}, "all_npy_bitwise_equal": True, "arrays_bitwise_equal": True}
    for name in NPY_NAMES:
        p1, p2 = b1_dir / "outputs" / name, b2_dir / "outputs" / name
        if p1.exists() and p2.exists():
            h1, h2 = sha256_file(p1), sha256_file(p2)
            same_hash = h1 == h2
            a1 = np.load(p1, allow_pickle=True)
            a2 = np.load(p2, allow_pickle=True)
            same_arr = _array_bitwise_equal(a1, a2)
            b1_vs_b2["files"][name] = {
                "sha256_r1": h1, "sha256_r2": h2,
                "file_bitwise_equal": bool(same_hash),
                "array_bitwise_equal": bool(same_arr),
            }
            b1_vs_b2["all_npy_bitwise_equal"] = b1_vs_b2["all_npy_bitwise_equal"] and same_hash
            b1_vs_b2["arrays_bitwise_equal"] = b1_vs_b2["arrays_bitwise_equal"] and same_arr
        else:
            b1_vs_b2["files"][name] = {"error": "missing"}
            b1_vs_b2["all_npy_bitwise_equal"] = False
            b1_vs_b2["arrays_bitwise_equal"] = False

    # Input validation from any run
    input_validation = None
    for rid in run_ids:
        mp = CASE_DIR / rid / "manifest.json"
        if mp.exists():
            input_validation = json.loads(mp.read_text(encoding="utf-8")).get("input_validation")
            break

    summary = {
        "case": "G0-5 CASE 4 (HighD real traffic offline prediction and planning)",
        "runs": runs,
        "run_ids": run_ids,
        "input_validation": input_validation,
        "run_B1_vs_B2_bitwise_equal": bool(b1_vs_b2["all_npy_bitwise_equal"]),
        "run_B1_vs_B2": b1_vs_b2,
        "report_path": "reproduction/G0_CASE4_REPRODUCTION_REPORT.md",
        "scope_note": "HighD 数据仅用于原始方法在真实交通轨迹上的离线预测与规划验证，不代表半挂卡车实车验证。",
    }
    (CASE_DIR / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    print(json.dumps({
        "comparison_summary": str(CASE_DIR / "comparison_summary.json"),
        "run_B1_vs_B2_bitwise_equal": summary["run_B1_vs_B2_bitwise_equal"],
        "runs": {rid: runs[rid].get("manifest", {}).get("passed") for rid in run_ids},
    }, indent=2, ensure_ascii=False))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--all", action="store_true", help="Run A, B r1, B r2 then aggregate")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    CASE_DIR.mkdir(parents=True, exist_ok=True)
    input_validation = validate_inputs(SRC)
    (CASE_DIR / "input_validation.json").write_text(
        json.dumps(input_validation, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    if not input_validation["all_valid"]:
        print(json.dumps(input_validation, indent=2, ensure_ascii=False), file=sys.stderr)
        raise SystemExit("Input validation failed")

    if args.aggregate_only:
        aggregate_runs()
        return
    if args.all:
        for rid, seed in [
            ("run_A_author_original", None),
            ("run_B_seed42_r1", 42),
            ("run_B_seed42_r2", 42),
        ]:
            run_one(rid, seed, input_validation)
        aggregate_runs()
        return
    if args.run_id is None:
        raise SystemExit("--run-id or --all or --aggregate-only required")
    run_one(args.run_id, args.seed, input_validation)


if __name__ == "__main__":
    main()
