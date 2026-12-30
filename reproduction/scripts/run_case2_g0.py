#!/usr/bin/env python3
"""G0-3 CASE 2 (SC-MPC) non-invasive original reproduction runner.

Copies Implementation/CASE_2_SCMPC_SIM into an isolated workdir, executes the
unmodified main.ipynb with a runtime hook injected before Cell 0, archives the
results, and runs numerical integrity checks. Also supports --analyze-only to
aggregate the three runs into comparison_summary.json and the completion marker.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import pickle
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "Implementation" / "CASE_2_SCMPC_SIM"
REPRO = REPO / "reproduction"
CASE_DIR = REPRO / "CASE_2"
SCRIPTS = REPRO / "scripts"
HOOK_FILE = SCRIPTS / "g0_case2_hook.py"
REPORT_PATH = REPRO / "G0_CASE2_REPRODUCTION_REPORT.md"

NPY_NAMES = ["t.npy", "State_EV_LOC.npy", "Ref_Speed_EV.npy", "Ref_Lane_EV.npy"]
SRC_EXCLUDE_DIRS = {"__pycache__", ".ipynb_checkpoints"}
SRC_EXCLUDE_FILES = {"Movie.mp4"}
RUNS = ["run_A_author_original", "run_B_seed42_r1", "run_B_seed42_r2"]
DIAG_KEYS = [
    "MU", "M", "X_State", "X_Pre", "OCC_SV", "Control_EV", "Prio_List",
    "Ref_Speed_All", "X_Hat", "P", "Y", "Ref_Speed", "Ref_Lane",
    "X_State_EV_LOC", "X_State_EV_GLO", "Trajectory_EV_LOC", "X_Po_All",
]
TIMING_COLUMNS = [
    "sort_ms", "imm_kf_final_ms", "ca_final_ms", "sc_mpc_final_ms",
    "sc_mpc_occ_ms", "sc_mpc_project_solver_ms", "sc_mpc_mt_solver_ms",
    "sc_mpc_opt_solver_ms", "imm_kf_project_solver_ms",
]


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
        if item.name in SRC_EXCLUDE_FILES:
            continue
        shutil.copy2(item, dst / item.name)


def ensure_environment_snapshot():
    env_path = CASE_DIR / "environment.txt"
    if env_path.exists():
        return
    CASE_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Environment snapshot",
        f"env_path={sys.prefix}",
        f"date={dt.datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"branch={git('branch', '--show-current')}",
        f"head={git('rev-parse', 'HEAD')}",
        f"python={sys.version.split()[0]}",
        f"python_executable={sys.executable}",
        "--- pip freeze ---",
    ]
    try:
        freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"]).decode()
        lines.extend(freeze.splitlines())
    except Exception as exc:
        lines.append(f"pip freeze failed: {exc}")
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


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


def _stats(values):
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return {}
    return {
        "n": int(a.size),
        "total": float(np.sum(a)),
        "mean": float(np.mean(a)),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(np.max(a)),
        "min": float(np.min(a)),
    }


def analyze_run(run_dir, workdir):
    outputs = run_dir / "outputs"
    figures = run_dir / "figures"
    figures.mkdir(exist_ok=True)

    npy = {name: np.load(outputs / name, allow_pickle=True) for name in NPY_NAMES}
    diag = {}
    pkl_path = outputs / "diagnostics_archive.pkl"
    if pkl_path.exists():
        with open(pkl_path, "rb") as f:
            diag = pickle.load(f)

    checks = {}
    checks["npy_files_present"] = all((outputs / n).exists() for n in NPY_NAMES)
    t = arr_to_float(npy["t.npy"])
    expected_t = np.arange(0, 0.32 * 100, 0.32)
    checks["time_array_ok"] = bool(t.shape == (100,) and np.allclose(t, expected_t, atol=1e-12))
    checks["time_start_end"] = [float(t[0]), float(t[-1])]
    checks["state_ev_shape"] = list(npy["State_EV_LOC.npy"].shape)
    checks["ref_speed_ev_shape"] = list(npy["Ref_Speed_EV.npy"].shape)
    checks["ref_lane_ev_shape"] = list(npy["Ref_Lane_EV.npy"].shape)
    checks["state_shapes_ok"] = bool(
        npy["State_EV_LOC.npy"].shape == (8, 100)
        and npy["Ref_Speed_EV.npy"].shape == (100,)
        and npy["Ref_Lane_EV.npy"].shape == (100,)
    )

    finite_report = {}
    for name in NPY_NAMES:
        a = arr_to_float(npy[name])
        finite_report[name] = {
            "n_nan": int(np.sum(np.isnan(a))),
            "n_inf": int(np.sum(np.isinf(a))),
        }
    checks["finite_report"] = finite_report
    checks["all_outputs_finite"] = all(v["n_nan"] == 0 and v["n_inf"] == 0 for v in finite_report.values())

    # Diagnostics checks
    mu = diag.get("MU")
    occ = diag.get("OCC_SV")
    xstate = diag.get("X_State")
    ctrl = diag.get("Control_EV")
    prio = diag.get("Prio_List")
    ref_all = diag.get("Ref_Speed_All")
    diag_checks = {}
    diag_checks["mu_len"] = len(mu) if mu is not None else None
    mu_bad_nonneg = []
    mu_bad_sum = []
    mu_none = []
    if mu is not None:
        for i, step_mu in enumerate(mu):
            if step_mu is None:
                mu_none.append(i)
                continue
            for car, probs in enumerate(step_mu):
                if probs is None:
                    mu_none.append([i, car])
                    continue
                p = np.asarray(probs, dtype=float)
                if np.any(p < -1e-12) or np.any(~np.isfinite(p)):
                    mu_bad_nonneg.append([i, car, p.tolist()])
                if abs(float(np.sum(p)) - 1.0) > 1e-6:
                    mu_bad_sum.append([i, car, float(np.sum(p))])
    diag_checks["mu_nonnegative_violations"] = mu_bad_nonneg[:20]
    diag_checks["mu_sum_violations"] = mu_bad_sum[:20]
    diag_checks["mu_none_count"] = len(mu_none)
    diag_checks["mu_nonneg_ok"] = len(mu_bad_nonneg) == 0
    diag_checks["mu_normalized_ok"] = len(mu_bad_sum) == 0

    occ_bad = []
    occ_none_count = 0
    occ_checked = 0
    occ_shapes = set()
    if occ is not None:
        for i, step_occ in enumerate(occ):
            if step_occ is None:
                occ_none_count += 1
                continue
            for car, o in enumerate(step_occ):
                if o is None:
                    occ_none_count += 1
                    continue
                arr = np.asarray(o, dtype=float)
                occ_checked += 1
                occ_shapes.add(tuple(arr.shape))
                if arr.ndim != 2 or arr.shape[0] != 4 or np.any(~np.isfinite(arr)):
                    occ_bad.append([i, car, list(arr.shape)])
                elif np.any(arr[2] < 0) or np.any(arr[3] < 0):
                    occ_bad.append([i, car, "negative_extent"])
    diag_checks["occ_invalid"] = occ_bad[:20]
    diag_checks["occ_ok"] = len(occ_bad) == 0
    diag_checks["occ_none_count"] = occ_none_count
    diag_checks["occ_arrays_checked"] = occ_checked
    diag_checks["occ_shapes"] = sorted(list(s) for s in occ_shapes)

    diag_checks["xstate_len"] = len(xstate) if xstate is not None else None
    diag_checks["xstate_lengths"] = sorted(set(len(s) for s in xstate)) if xstate else None
    diag_checks["control_ev_len"] = len(ctrl) if ctrl is not None else None
    diag_checks["control_ev_shapes"] = sorted(set(tuple(np.asarray(c).shape) for c in ctrl)) if ctrl else None
    diag_checks["prio_list_len"] = len(prio) if prio is not None else None
    diag_checks["prio_list_lengths"] = sorted(set(len(p) for p in prio)) if prio else None
    diag_checks["ref_speed_all_len"] = len(ref_all) if ref_all is not None else None
    diag_checks["ref_speed_all_lengths"] = sorted(set(len(r) for r in ref_all)) if ref_all else None
    diag_checks["diagnostics_keys_present"] = sorted(diag.keys())
    checks["diagnostics"] = diag_checks

    # Solver status aggregation
    solver_rows = []
    with open(run_dir / "solver_status.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            solver_rows.append(row)
    status_counts = {}
    failures = []
    source_counts = {}
    source_status_counts = {}
    failure_sources = {}
    failure_steps = set()
    n_exceptions = 0
    for row in solver_rows:
        st = row["return_status"] or "UNKNOWN"
        status_counts[st] = status_counts.get(st, 0) + 1
        src = row["source"]
        source_counts[src] = source_counts.get(src, 0) + 1
        key = f"{src}::{st}"
        source_status_counts[key] = source_status_counts.get(key, 0) + 1
        ok = str(row["success"]).lower() in ("true", "1")
        if row.get("error"):
            n_exceptions += 1
        if not ok or st != "Solve_Succeeded":
            failures.append({k: row[k] for k in ("call_index", "step_k", "source", "return_status", "success", "error")})
            failure_sources[src] = failure_sources.get(src, 0) + 1
            if row["step_k"] not in ("", None):
                failure_steps.add(int(float(row["step_k"])))
    solver_summary = {
        "total_calls": len(solver_rows),
        "status_counts": status_counts,
        "source_counts": source_counts,
        "source_status_counts": source_status_counts,
        "n_failures": len(failures),
        "n_exceptions": n_exceptions,
        "failure_steps": sorted(failure_steps),
        "failure_sources": failure_sources,
        "failures": failures[:50],
        "success_count": sum(1 for r in solver_rows if str(r["success"]).lower() in ("true", "1")),
    }

    # Timing stats
    timing_rows = []
    with open(run_dir / "timing.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            timing_rows.append(row)
    total_ms = np.array([float(r["total_step_ms"]) for r in timing_rows], dtype=float)
    timing_summary = {
        "n_steps": len(timing_rows),
        "steps_recorded": int(sum(1 for r in timing_rows if float(r["total_step_ms"]) > 0)),
        "total_ms": float(np.sum(total_ms)),
        "mean_ms": float(np.mean(total_ms)),
        "p50_ms": float(np.percentile(total_ms, 50)),
        "p95_ms": float(np.percentile(total_ms, 95)),
        "p99_ms": float(np.percentile(total_ms, 99)),
        "max_ms": float(np.max(total_ms)),
        "min_ms": float(np.min(total_ms)),
        "breakdown": {},
    }
    for col in TIMING_COLUMNS:
        vals = np.array([float(r.get(col, 0.0)) for r in timing_rows], dtype=float)
        timing_summary["breakdown"][col] = _stats(vals)

    # Compare with original tracked npy
    orig_dir = SRC
    comparison = {}
    for name in NPY_NAMES:
        comparison[name] = compare_arrays(outputs / name, orig_dir / name)
    comparison_summary = {
        "per_file": comparison,
        "lane_match_rate_ev": comparison["Ref_Lane_EV.npy"].get("lane_match_rate"),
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

    xstate = diag.get("X_State")
    if xstate is not None:
        fig, ax = plt.subplots(figsize=(10, 4))
        for car in range(6):
            xs = [float(xstate[i][car][0]) for i in range(len(xstate))]
            ys = [float(xstate[i][car][3]) for i in range(len(xstate))]
            ax.plot(xs, ys, label=f"Car {car}")
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.set_title("CASE 2 SC-MPC vehicle trajectories (global frame)")
        ax.legend(ncol=3, fontsize=8)
        fig.tight_layout()
        fig.savefig(figures / "trajectory.png", dpi=120)
        plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(t, arr_to_float(np.load(outputs / "Ref_Speed_EV.npy", allow_pickle=True)), label="Ref_Speed_EV")
    axes[0].set_ylabel("m/s")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(t, arr_to_float(np.load(outputs / "Ref_Lane_EV.npy", allow_pickle=True)), label="Ref_Lane_EV")
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel("y [m]")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "reference_speed_lane.png", dpi=120)
    plt.close(fig)

    with open(run_dir / "timing.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    step_ms = np.array([float(r["total_step_ms"]) for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(step_ms, bins=20, color="tab:blue")
    axes[0].set_xlabel("Step total time [ms]")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Per-step wall time")
    with open(run_dir / "solver_status.csv", newline="", encoding="utf-8") as f:
        srows = list(csv.DictReader(f))
    sw = np.array([float(r["wall_ms"]) for r in srows])
    axes[1].hist(sw, bins=40, color="tab:orange")
    axes[1].set_xlabel("IPOPT call wall time [ms]")
    axes[1].set_title(f"IPOPT calls (n={len(sw)})")
    fig.tight_layout()
    fig.savefig(figures / "timing_histogram.png", dpi=120)
    plt.close(fig)

    orig_dir = SRC
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for name in ["Ref_Speed_EV.npy"]:
        new = arr_to_float(np.load(outputs / name, allow_pickle=True))
        orig = arr_to_float(np.load(orig_dir / name, allow_pickle=True))
        axes[0].plot(t, new, label=f"{name} (G0 CASE 2)")
        axes[0].plot(t, orig, "--", label=f"{name} (orig)")
    axes[0].legend(fontsize=7)
    axes[0].set_ylabel("m/s")
    axes[0].grid(True, alpha=0.3)
    for name in ["Ref_Lane_EV.npy"]:
        new = arr_to_float(np.load(outputs / name, allow_pickle=True))
        orig = arr_to_float(np.load(orig_dir / name, allow_pickle=True))
        axes[1].plot(t, new, label=f"{name} (G0 CASE 2)")
        axes[1].plot(t, orig, "--", label=f"{name} (orig)")
    axes[1].legend(fontsize=7)
    axes[1].set_ylabel("y [m]")
    axes[1].grid(True, alpha=0.3)
    new_state = arr_to_float(np.load(outputs / "State_EV_LOC.npy", allow_pickle=True))
    orig_state = arr_to_float(np.load(orig_dir / "State_EV_LOC.npy", allow_pickle=True))
    axes[2].plot(t, new_state[3, :], label="State_EV_LOC vx (G0 CASE 2)")
    axes[2].plot(t, orig_state[3, :], "--", label="State_EV_LOC vx (orig)")
    axes[2].legend(fontsize=7)
    axes[2].set_xlabel("t [s]")
    axes[2].set_ylabel("vx [m/s]")
    axes[2].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "comparison_original.png", dpi=120)
    plt.close(fig)


def write_summary(run_dir, run_id, seed, manifest, result):
    if "checks" not in result:
        lines = [
            f"# G0 CASE 2 复现运行摘要：{run_id}",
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
    solver = result["solver"]
    timing = result["timing"]
    comp = result["comparison_original"]
    diag = checks["diagnostics"]
    lines = []
    lines.append(f"# G0 CASE 2 复现运行摘要：{run_id}")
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
    lines.append(f"- 19 个 Notebook 单元全部无异常执行：`{manifest['notebook_cells_executed_ok']}`")
    lines.append(f"- 时间数组 0..31.68 s、长度 100：`{checks['time_array_ok']}`")
    lines.append(f"- State_EV_LOC 形状 `{checks['state_ev_shape']}`，Ref_Speed_EV 形状 `{checks['ref_speed_ev_shape']}`，Ref_Lane_EV 形状 `{checks['ref_lane_ev_shape']}`")
    lines.append(f"- 全部输出有限（无 NaN/Inf）：`{checks['all_outputs_finite']}`")
    lines.append(f"- 诊断变量 X_State 长度：`{diag['xstate_len']}`，每步车辆数：`{diag['xstate_lengths']}`")
    lines.append(f"- Control_EV 长度：`{diag['control_ev_len']}`，形状：`{diag['control_ev_shapes']}`")
    lines.append(f"- Prio_List 长度：`{diag['prio_list_len']}`，Ref_Speed_All 长度：`{diag['ref_speed_all_len']}`")
    lines.append("")
    lines.append("## 数值检查")
    lines.append("")
    lines.append(f"- MU 长度：`{diag['mu_len']}`，非负违规数：`{len(diag['mu_nonnegative_violations'])}`，归一化违规数：`{len(diag['mu_sum_violations'])}`，None 计数：`{diag['mu_none_count']}`")
    lines.append(f"- 占用 OCC_SV 无效项：`{len(diag['occ_invalid'])}`，None 计数：`{diag['occ_none_count']}`，已检查数组数：`{diag['occ_arrays_checked']}`，形状：`{diag['occ_shapes']}`")
    lines.append("")
    lines.append("## IPOPT 求解状态")
    lines.append("")
    lines.append(f"- 总调用次数：`{solver['total_calls']}`，成功数：`{solver['success_count']}`，非成功数：`{solver['n_failures']}`，异常数：`{solver.get('n_exceptions')}`")
    lines.append(f"- 状态分布：`{json.dumps(solver['status_counts'], ensure_ascii=False)}`")
    lines.append(f"- 调用来源分布：`{json.dumps(solver['source_counts'], ensure_ascii=False)}`")
    lines.append(f"- (source, return_status) 聚合：`{json.dumps(solver['source_status_counts'], ensure_ascii=False)}`")
    lines.append(f"- 非成功调用来源分布：`{json.dumps(solver.get('failure_sources', {}), ensure_ascii=False)}`")
    lines.append(f"- 非成功调用步号：`{solver.get('failure_steps', [])}`")
    if solver["failures"]:
        lines.append(f"- 失败调用（前 50 条）：`{json.dumps(solver['failures'], ensure_ascii=False)}`")
    lines.append("")
    lines.append("## 每步耗时统计（ms）")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("|---|---:|")
    lines.append(f"| 步数 | {timing['n_steps']} |")
    lines.append(f"| 总耗时 | {timing['total_ms']:.3f} |")
    lines.append(f"| 均值 | {timing['mean_ms']:.3f} |")
    lines.append(f"| P50 | {timing['p50_ms']:.3f} |")
    lines.append(f"| P95 | {timing['p95_ms']:.3f} |")
    lines.append(f"| P99 | {timing['p99_ms']:.3f} |")
    lines.append(f"| Max | {timing['max_ms']:.3f} |")
    lines.append("")
    lines.append("### 分项耗时统计（ms，99 步聚合）")
    lines.append("")
    lines.append("| 分项 | 均值 | P50 | P95 | P99 | Max | 总计 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for col, st in timing["breakdown"].items():
        lines.append(
            f"| {col} | {st['mean']:.3f} | {st['p50']:.3f} | {st['p95']:.3f} | "
            f"{st['p99']:.3f} | {st['max']:.3f} | {st['total']:.3f} |"
        )
    lines.append("")
    lines.append("## 与原始 `.npy` 基线对照")
    lines.append("")
    lines.append("| 文件 | 形状匹配 | MaxAbsDiff | RMSE | 车道匹配率 |")
    lines.append("|---|---|---:|---:|---:|")
    for name, c in comp["per_file"].items():
        lines.append(
            f"| {name} | {c.get('shape_match')} | "
            f"{c.get('max_abs_diff', 'NA')} | {c.get('rmse', 'NA')} | {c.get('lane_match_rate', '-')} |"
        )
    lines.append("")
    lines.append("## 产物")
    lines.append("")
    lines.append("- `outputs/`：4 个 `.npy` 与 `diagnostics_archive.pkl`（未提交 Git）")
    lines.append("- `figures/`：4 个诊断/对比 PNG 与 `Movie.mp4`（MP4 未提交 Git）")
    lines.append("- `solver_status.csv`、`timing.csv`、`manifest.json`")
    lines.append("")
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def extract_notebook_params(nb_path):
    """Extract raw parameter assignments from notebook parameter cells (8, 10, 12)."""
    import nbformat
    nb = nbformat.read(nb_path, as_version=4)
    text = "\n".join(nb.cells[i].source for i in (8, 10, 12) if i < len(nb.cells))
    keys = [
        "Ts", "N", "N_Lane", "N_M", "N_M_EV", "N_Car", "index_EV",
        "L_Width", "l_veh", "w_veh", "Th_long", "Th_short", "DSV", "DEV",
        "l_f", "l_r", "acc", "infinity", "epsilon", "K_SCMPC", "K_sampling",
        "K_N", "kb", "index_Bro", "ispeed_EV", "ixposition_EV",
    ]
    out = {}
    for key in keys:
        m = re.search(rf"^\s*{re.escape(key)}\s*=\s*(.+?)\s*(?:#.*)?$", text, flags=re.M)
        if m:
            out[key] = m.group(1).strip()
    return out


def load_run(run_id):
    d = CASE_DIR / run_id
    manifest = json.loads((d / "manifest.json").read_text()) if (d / "manifest.json").exists() else {}
    solver_rows = []
    if (d / "solver_status.csv").exists():
        with open(d / "solver_status.csv", newline="", encoding="utf-8") as f:
            solver_rows = list(csv.DictReader(f))
    timing_rows = []
    if (d / "timing.csv").exists():
        with open(d / "timing.csv", newline="", encoding="utf-8") as f:
            timing_rows = list(csv.DictReader(f))
    status_counts = {}
    source_counts = {}
    source_status_counts = {}
    for r in solver_rows:
        status_counts[r["return_status"]] = status_counts.get(r["return_status"], 0) + 1
        source_counts[r["source"]] = source_counts.get(r["source"], 0) + 1
        key = f"{r['source']}::{r['return_status']}"
        source_status_counts[key] = source_status_counts.get(key, 0) + 1
    tot = np.array([float(r["total_step_ms"]) for r in timing_rows], dtype=float)
    timing = {}
    if tot.size:
        timing = {
            "n_steps": int(tot.size),
            "steps_recorded": int(np.sum(tot > 0)),
            "total_ms": float(np.sum(tot)),
            "mean_ms": float(np.mean(tot)),
            "p50_ms": float(np.percentile(tot, 50)),
            "p95_ms": float(np.percentile(tot, 95)),
            "p99_ms": float(np.percentile(tot, 99)),
            "max_ms": float(np.max(tot)),
            "min_ms": float(np.min(tot)),
            "breakdown": {},
        }
        for col in TIMING_COLUMNS:
            timing["breakdown"][col] = _stats([float(r.get(col, 0.0)) for r in timing_rows])
    solver = {
        "total_calls": len(solver_rows),
        "status_counts": status_counts,
        "source_counts": source_counts,
        "source_status_counts": source_status_counts,
        "success_count": sum(1 for r in solver_rows if str(r["success"]).lower() in ("true", "1")),
        "n_failures": sum(
            1 for r in solver_rows
            if str(r["success"]).lower() not in ("true", "1") or r["return_status"] != "Solve_Succeeded"
        ),
        "n_exceptions": sum(1 for r in solver_rows if r.get("error")),
    }
    diag = {}
    pkl = d / "outputs" / "diagnostics_archive.pkl"
    if pkl.exists():
        with open(pkl, "rb") as f:
            diag = pickle.load(f)
    return {"manifest": manifest, "solver": solver, "timing": timing, "diag": diag, "dir": d}


def compare_values(a, b, path=""):
    if a is None or b is None:
        return {"path": path, "equal": a is None and b is None, "type": "none"}
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return {"path": path, "equal": False, "type": "dict_keys"}
        parts = [compare_values(a[k], b[k], f"{path}.{k}") for k in a]
        return {
            "path": path,
            "equal": all(p["equal"] for p in parts),
            "max_abs_diff": max((p.get("max_abs_diff", 0.0) for p in parts), default=0.0),
            "n_mismatch_parts": sum(1 for p in parts if not p["equal"]),
        }
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return {"path": path, "equal": False, "type": "list_len", "len_a": len(a), "len_b": len(b)}
        parts = [compare_values(x, y, f"{path}[{i}]") for i, (x, y) in enumerate(zip(a, b))]
        return {
            "path": path,
            "equal": all(p["equal"] for p in parts),
            "max_abs_diff": max((p.get("max_abs_diff", 0.0) for p in parts), default=0.0),
            "n_mismatch_parts": sum(1 for p in parts if not p["equal"]),
        }
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        aa, bb = np.asarray(a), np.asarray(b)
        if aa.shape != bb.shape:
            return {"path": path, "equal": False, "type": "array_shape", "shape_a": list(aa.shape), "shape_b": list(bb.shape)}
        if aa.dtype == object or bb.dtype == object:
            parts = [compare_values(x, y, f"{path}[{idx}]") for idx, (x, y) in enumerate(zip(aa.flat, bb.flat))]
            return {
                "path": path,
                "equal": all(p["equal"] for p in parts),
                "max_abs_diff": max((p.get("max_abs_diff", 0.0) for p in parts), default=0.0),
                "n_mismatch": sum(1 for p in parts if not p["equal"]),
                "type": "object_array",
            }
        equal = bool(np.array_equal(aa, bb, equal_nan=True))
        if np.issubdtype(aa.dtype, np.number):
            diff = np.abs(aa.astype(float) - bb.astype(float))
            diff = diff[np.isfinite(diff)]
            return {
                "path": path,
                "equal": equal,
                "max_abs_diff": float(np.max(diff)) if diff.size else 0.0,
                "n_mismatch": int(np.sum(diff > 0)),
                "type": "array",
            }
        return {"path": path, "equal": equal, "type": str(aa.dtype)}
    try:
        fa, fb = float(a), float(b)
        diff = abs(fa - fb)
        return {
            "path": path,
            "equal": bool(fa == fb or (np.isnan(fa) and np.isnan(fb))),
            "max_abs_diff": 0.0 if np.isnan(diff) else diff,
            "type": "scalar",
        }
    except Exception:
        return {"path": path, "equal": a == b, "type": "other"}


def compare_runs(a, b):
    out = {}
    npy_cmp = {}
    npy_sha_equal = {}
    for name in NPY_NAMES:
        pa, pb = a["dir"] / "outputs" / name, b["dir"] / "outputs" / name
        if pa.exists() and pb.exists():
            aa, bb = np.load(pa, allow_pickle=True), np.load(pb, allow_pickle=True)
            npy_cmp[name] = compare_values(aa, bb, name)
            npy_sha_equal[name] = sha256_file(pa) == sha256_file(pb)
    out["npy"] = npy_cmp
    out["npy_sha256_equal"] = npy_sha_equal
    out["npy_files_bitwise_equal"] = bool(npy_sha_equal) and all(npy_sha_equal.values())
    out["npy_all_exact_equal"] = all(v["equal"] for v in npy_cmp.values())
    diag_cmp = {}
    for key in DIAG_KEYS:
        if key in a["diag"] and key in b["diag"]:
            diag_cmp[key] = compare_values(a["diag"][key], b["diag"][key], key)
    out["diagnostics"] = diag_cmp
    out["diagnostics_all_exact_equal"] = all(v["equal"] for v in diag_cmp.values())
    sa = a["solver"]
    sb = b["solver"]
    out["solver_summary_equal"] = (
        sa.get("status_counts") == sb.get("status_counts")
        and sa.get("total_calls") == sb.get("total_calls")
        and sa.get("source_counts") == sb.get("source_counts")
        and sa.get("source_status_counts") == sb.get("source_status_counts")
    )
    out["bitwise_equal"] = bool(out["npy_files_bitwise_equal"] and out["diagnostics_all_exact_equal"])
    return out


def config_comparison():
    p1 = extract_notebook_params(REPO / "Implementation" / "CASE_1_ISAMPC_SIM" / "main.ipynb")
    p2 = extract_notebook_params(SRC / "main.ipynb")
    return {
        "case1": {
            "notebook": "Implementation/CASE_1_ISAMPC_SIM/main.ipynb",
            "ev_planner_module": "Implementation/CASE_1_ISAMPC_SIM/ISA_MPC.py (class ISA_MPC)",
            "occupancy_method": "SafetyAwareOccupancy + GMM_Model (epsilon=0.8)",
            "params_raw": p1,
        },
        "case2": {
            "notebook": "Implementation/CASE_2_SCMPC_SIM/main.ipynb",
            "ev_planner_module": "Implementation/CASE_2_SCMPC_SIM/SC_MPC.py (class SC_MPC)",
            "occupancy_method": "ScenarioObstacleRealization + SamplingGeneration (K_SCMPC=15)",
            "params_raw": p2,
        },
        "key_differences": [
            {"item": "EV planner class/module", "case1": "ISA_MPC.py / ISA_MPC", "case2": "SC_MPC.py / SC_MPC"},
            {"item": "occupancy construction", "case1": "SafetyAwareOccupancy + GMM_Model (Gaussian mixture, epsilon=0.8)", "case2": "ScenarioObstacleRealization + SamplingGeneration (scenario sampling, K_SCMPC=15)"},
            {"item": "EV safety/sampling parameter", "case1": "epsilon=0.8", "case2": "K_SCMPC=15 (no epsilon)"},
            {"item": "K_sampling", "case1": "30 (SV variance sampling in IAIMM_KF LongSampSymb/LatSampSymb)", "case2": "30 (scenario sampling per selected mode in SC_MPC)"},
            {"item": "IAIMM_KF variance outputs", "case1": "returns X_Var/Y_Var", "case2": "does not return X_Var/Y_Var; no sampling symbols"},
            {"item": "Notebook saved .npy outputs", "case1": "7 files (t, State_EV_LOC, Ref_Speed_EV, Ref_Lane_EV, Ref_Speed_SV4, Ref_Lane_SV4, State_SV4)", "case2": "4 files (t, State_EV_LOC, Ref_Speed_EV, Ref_Lane_EV)"},
            {"item": "RNG usage in simulation", "case1": "No np.random in ISA_MPC occupancy path", "case2": "np.random.uniform in ScenarioObstacleRealization and np.random.randint in SamplingGeneration"},
            {"item": "Shared parameters", "case1": "Ts=0.32, N=25, K_N=100 (99 updates), N_Car=6, index_EV=5, N_Lane=3, N_M=7, N_M_EV=3, kb=3, index_Bro=3, ispeed_EV=105 km/h, same initial states, Q/R, Th_short=1.5, Th_long=2, SpeedLim, Weight, vehicle dims", "case2": "same"},
        ],
    }


def analyze_only():
    loaded = {rid: load_run(rid) for rid in RUNS}
    summary = {"runs": {}, "comparisons": {}, "config_comparison": config_comparison()}
    for rid, r in loaded.items():
        summary["runs"][rid] = {
            "manifest": {
                "passed": r["manifest"].get("passed"),
                "seed": r["manifest"].get("random_seed"),
                "notebook_ok": r["manifest"].get("notebook_cells_executed_ok"),
                "total_wall_seconds": r["manifest"].get("total_wall_seconds"),
                "linear_solver": r["manifest"].get("linear_solver"),
                "hook_meta": r["manifest"].get("hook_meta"),
            },
            "solver": r["solver"],
            "timing": r["timing"],
            "comparison_original": r["manifest"].get("result", {}).get("comparison_original", {}),
        }
    summary["comparisons"]["B1_vs_B2"] = compare_runs(loaded["run_B_seed42_r1"], loaded["run_B_seed42_r2"])
    summary["comparisons"]["A_vs_B1"] = compare_runs(loaded["run_A_author_original"], loaded["run_B_seed42_r1"])
    case1_ref = REPRO / "CASE_1" / "comparison_summary.json"
    if case1_ref.exists():
        c1 = json.loads(case1_ref.read_text())
        summary["case1_reference"] = {
            rid: {
                "solver": v.get("solver"),
                "timing": v.get("timing"),
            }
            for rid, v in c1.get("runs", {}).items()
        }
    out_path = CASE_DIR / "comparison_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    marker = {
        "status": "completed" if REPORT_PATH.exists() else "runs_completed",
        "runs": RUNS,
        "report_path": str(REPORT_PATH.relative_to(REPO)),
        "run_B1_vs_B2_bitwise_equal": bool(
            summary["comparisons"]["B1_vs_B2"].get("bitwise_equal", False)
        ),
        "key_metrics": {
            rid: {
                "passed": summary["runs"][rid]["manifest"].get("passed"),
                "total_wall_seconds": summary["runs"][rid]["manifest"].get("total_wall_seconds"),
                "solver_total_calls": summary["runs"][rid]["solver"].get("total_calls"),
                "solver_status_counts": summary["runs"][rid]["solver"].get("status_counts"),
                "solver_source_status_counts": summary["runs"][rid]["solver"].get("source_status_counts"),
                "timing_total_ms": summary["runs"][rid]["timing"].get("total_ms"),
                "timing_mean_ms": summary["runs"][rid]["timing"].get("mean_ms"),
                "timing_p50_ms": summary["runs"][rid]["timing"].get("p50_ms"),
                "timing_p95_ms": summary["runs"][rid]["timing"].get("p95_ms"),
                "timing_p99_ms": summary["runs"][rid]["timing"].get("p99_ms"),
                "timing_max_ms": summary["runs"][rid]["timing"].get("max_ms"),
                "comparison_original": summary["runs"][rid].get("comparison_original"),
            }
            for rid in RUNS
        },
    }
    marker_path = CASE_DIR / ".wave2_done.json"
    marker_path.write_text(json.dumps(marker, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    if args.analyze_only:
        analyze_only()
        return
    if not args.run_id:
        ap.error("--run-id is required unless --analyze-only is used")

    ensure_environment_snapshot()
    run_id = args.run_id
    run_dir = CASE_DIR / run_id
    workdir = run_dir / "workdir"
    outputs_dir = run_dir / "outputs"
    figures_dir = run_dir / "figures"

    if run_dir.exists():
        shutil.rmtree(run_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    copy_workdir(SRC, workdir)

    source_hashes = []
    all_copy_ok = True
    for item in sorted(SRC.iterdir()):
        if item.name in SRC_EXCLUDE_DIRS or item.name in SRC_EXCLUDE_FILES or item.is_dir():
            continue
        copied = workdir / item.name
        h_src = sha256_file(item)
        h_copy = sha256_file(copied)
        ok = h_src == h_copy
        all_copy_ok = all_copy_ok and ok
        source_hashes.append(f"{'OK' if ok else 'MISMATCH'}  {h_copy}  {item.name}  (orig {h_src})")
    (run_dir / "source_hashes.txt").write_text("\n".join(source_hashes) + "\n", encoding="utf-8")

    env_snapshot = CASE_DIR / "environment.txt"
    if env_snapshot.exists():
        shutil.copy2(env_snapshot, run_dir / "environment.txt")

    start_time = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    t_start = time.perf_counter()
    setup_code = build_setup_code(run_dir, workdir, args.seed)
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

    result = {}
    diag = {}
    if outputs_dir.joinpath("diagnostics_archive.pkl").exists() and all((outputs_dir / n).exists() for n in NPY_NAMES):
        result, diag = analyze_run(run_dir, workdir)
        make_figures(run_dir, result, diag)
    else:
        result = {"error": "missing outputs for analysis"}

    def pkg_versions():
        import importlib
        vers = {}
        for mod in ["numpy", "scipy", "matplotlib", "casadi", "skimage", "nbclient", "nbconvert", "ipykernel"]:
            try:
                m = importlib.import_module(mod)
                vers[mod] = getattr(m, "__version__", "?")
            except Exception as exc:
                vers[mod] = f"ERR:{exc}"
        return vers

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
        "environment": {
            "os": platform.platform(),
            "cpu": platform.processor(),
            "python": sys.version.split()[0],
            "python_executable": sys.executable,
            "packages": pkg_versions(),
        },
        "linear_solver": "mumps (ma57 option removed per README fallback; verified unavailable in G0-1)",
        "experiment_params": {
            "Ts": 0.32, "N": 25, "K_N": 100, "loop_updates": 99,
            "N_Car": 6, "index_EV": 5, "N_Lane": 3, "N_M": 7, "N_M_EV": 3,
            "K_SCMPC": 15, "K_sampling": 30, "kb": 3, "index_Bro": 3,
            "ispeed_EV_kmh": 105, "acc_SV4": -1.2,
        },
        "random_seed": args.seed,
        "random_seed_traceable": args.seed is not None,
        "hook_meta": result.get("hook_meta", {}),
        "start_time": start_time,
        "end_time": end_time,
        "total_wall_seconds": total_wall,
        "notebook_execution_seconds": nb_elapsed,
        "notebook_cells_executed_ok": notebook_ok and len(nb.cells) == 19 if nb is not None else False,
        "notebook_error_outputs": errs if nb is not None else [],
        "error": error_info,
        "outputs": {
            name: {"path": f"outputs/{name}", "sha256": sha256_file(outputs_dir / name)}
            for name in NPY_NAMES if (outputs_dir / name).exists()
        },
        "movie": movie_info,
        "result": result,
        "passed": bool(
            notebook_ok and all_copy_ok and result.get("checks", {}).get("all_outputs_finite")
            and result.get("checks", {}).get("time_array_ok")
            and result.get("checks", {}).get("state_shapes_ok")
            and result.get("checks", {}).get("diagnostics", {}).get("mu_nonneg_ok")
            and result.get("checks", {}).get("diagnostics", {}).get("mu_normalized_ok")
            and result.get("checks", {}).get("diagnostics", {}).get("occ_ok")
            and result.get("checks", {}).get("diagnostics", {}).get("xstate_len") == 100
            and result.get("solver", {}).get("total_calls", 0) > 0
            and result.get("solver", {}).get("n_exceptions", 1) == 0
            and result.get("timing", {}).get("steps_recorded", 0) == 99
            and result.get("hook_meta", {}).get("hook_errors") == []
        ),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    if result:
        write_summary(run_dir, run_id, args.seed, manifest, result)

    print(json.dumps({
        "run_id": run_id,
        "passed": manifest["passed"],
        "notebook_ok": manifest["notebook_cells_executed_ok"],
        "total_wall_seconds": total_wall,
        "solver": result.get("solver", {}),
        "timing": {k: v for k, v in result.get("timing", {}).items() if k != "breakdown"},
    }, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
