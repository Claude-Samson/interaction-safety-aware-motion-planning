#!/usr/bin/env python3
"""G0-2 CASE 1 non-invasive reproduction runner.

Copies Implementation/CASE_1_ISAMPC_SIM into an isolated workdir, executes the
unmodified main.ipynb with a runtime hook injected before Cell 0, archives the
results, and runs numerical integrity checks.
"""
import argparse
import asyncio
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
SRC = REPO / "Implementation" / "CASE_1_ISAMPC_SIM"
REPRO = REPO / "reproduction"
CASE_DIR = REPRO / "CASE_1"
SCRIPTS = REPRO / "scripts"
HOOK_FILE = SCRIPTS / "g0_runtime_hook.py"

NPY_NAMES = [
    "t.npy", "State_EV_LOC.npy", "Ref_Speed_EV.npy", "Ref_Lane_EV.npy",
    "Ref_Speed_SV4.npy", "Ref_Lane_SV4.npy", "State_SV4.npy",
]
SRC_EXCLUDE_DIRS = {"__pycache__", ".ipynb_checkpoints"}
SRC_EXCLUDE_FILES = {"Movie.mp4"}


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
                # Append temporarily so nbclient's nb.cells[cell_index] assignment
                # cannot overwrite any original cell, then remove it.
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
        # compare rounded lane centre values / numeric equality tolerance
        out["lane_match_rate"] = float(np.mean(np.abs(diff) < 1e-6))
    return out


def analyze_run(run_dir, workdir):
    outputs = run_dir / "outputs"
    figures = run_dir / "figures"
    figures.mkdir(exist_ok=True)

    # Load archived outputs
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
    expected_t = np.arange(0, 0.32 * 100, 0.32)
    checks["time_array_ok"] = bool(t.shape == (100,) and np.allclose(t, expected_t, atol=1e-12))
    checks["time_start_end"] = [float(t[0]), float(t[-1])]
    checks["state_ev_shape"] = list(npy["State_EV_LOC.npy"].shape)
    checks["state_sv4_shape"] = list(npy["State_SV4.npy"].shape)
    checks["state_shapes_ok"] = bool(
        npy["State_EV_LOC.npy"].shape == (8, 100) and npy["State_SV4.npy"].shape == (6, 100)
    )

    # NaN/Inf checks
    finite_report = {}
    for name in NPY_NAMES:
        if name == "t.npy":
            continue
        a = arr_to_float(npy[name])
        finite_report[name] = {
            "n_nan": int(np.sum(~np.isfinite(a))),
            "n_inf": int(np.sum(np.isinf(a))),
        }
    checks["finite_report"] = finite_report
    checks["all_outputs_finite"] = all(v["n_nan"] == 0 and v["n_inf"] == 0 for v in finite_report.values())

    # Diagnostics checks
    mu = diag.get("MU")
    xvar = diag.get("X_Var")
    yvar = diag.get("Y_Var")
    occ = diag.get("OCC_SV")
    xstate = diag.get("X_State")
    ctrl = diag.get("Control_EV")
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

    var_bad = []
    var_none_count = 0
    var_checked = 0
    for name, var in [("X_Var", xvar), ("Y_Var", yvar)]:
        if var is None:
            continue
        for i, step_v in enumerate(var):
            if step_v is None:
                var_none_count += 1
                continue
            for car, modes in enumerate(step_v):
                if modes is None:
                    var_none_count += 1
                    continue
                items = modes if isinstance(modes, (list, tuple)) else [modes]
                for mode_i, v in enumerate(items):
                    if v is None:
                        var_none_count += 1
                        continue
                    arr = np.asarray(v, dtype=float)
                    var_checked += 1
                    if np.any(arr < -1e-12) or np.any(~np.isfinite(arr)):
                        var_bad.append([name, i, car, mode_i, float(np.nanmin(arr)), float(np.nanmax(arr))])
    diag_checks["variance_nonnegative_violations"] = var_bad[:20]
    diag_checks["variance_ok"] = len(var_bad) == 0
    diag_checks["variance_none_count"] = var_none_count
    diag_checks["variance_arrays_checked"] = var_checked

    occ_bad = []
    occ_none_count = 0
    occ_checked = 0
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
                if arr.ndim != 2 or arr.shape[0] != 4 or np.any(~np.isfinite(arr)):
                    occ_bad.append([i, car, list(arr.shape)])
                elif np.any(arr[2] < 0) or np.any(arr[3] < 0):
                    occ_bad.append([i, car, "negative_extent"])
    diag_checks["occ_invalid"] = occ_bad[:20]
    diag_checks["occ_ok"] = len(occ_bad) == 0
    diag_checks["occ_none_count"] = occ_none_count
    diag_checks["occ_arrays_checked"] = occ_checked

    diag_checks["xstate_len"] = len(xstate) if xstate is not None else None
    diag_checks["xstate_lengths"] = sorted(set(len(s) for s in xstate)) if xstate else None
    diag_checks["control_ev_len"] = len(ctrl) if ctrl is not None else None
    diag_checks["control_ev_shapes"] = sorted(set(tuple(np.asarray(c).shape) for c in ctrl)) if ctrl else None
    checks["diagnostics"] = diag_checks

    # Solver status aggregation
    solver_rows = []
    with open(run_dir / "solver_status.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            solver_rows.append(row)
    status_counts = {}
    failures = []
    source_counts = {}
    for row in solver_rows:
        st = row["return_status"] or "UNKNOWN"
        status_counts[st] = status_counts.get(st, 0) + 1
        src = row["source"]
        source_counts[src] = source_counts.get(src, 0) + 1
        ok = str(row["success"]).lower() in ("true", "1")
        if not ok or st != "Solve_Succeeded":
            failures.append({k: row[k] for k in ("call_index", "step_k", "source", "return_status", "success", "error")})
    failure_steps = sorted({int(float(r["step_k"])) for r in solver_rows if r["step_k"] not in ("", None) and (str(r["success"]).lower() not in ("true", "1") or r["return_status"] != "Solve_Succeeded")})
    failure_sources = {}
    n_exceptions = 0
    for r in solver_rows:
        ok = str(r["success"]).lower() in ("true", "1")
        if not ok or r["return_status"] != "Solve_Succeeded":
            src = r["source"]
            failure_sources[src] = failure_sources.get(src, 0) + 1
        if r.get("error"):
            n_exceptions += 1
    solver_summary = {
        "total_calls": len(solver_rows),
        "status_counts": status_counts,
        "source_counts": source_counts,
        "n_failures": len(failures),
        "n_exceptions": n_exceptions,
        "failure_steps": failure_steps,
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
        "steps_recorded": sum(1 for r in timing_rows if float(r["total_step_ms"]) > 0),
        "total_ms": float(np.sum(total_ms)),
        "mean_ms": float(np.mean(total_ms)),
        "p50_ms": float(np.percentile(total_ms, 50)),
        "p95_ms": float(np.percentile(total_ms, 95)),
        "p99_ms": float(np.percentile(total_ms, 99)),
        "max_ms": float(np.max(total_ms)),
        "min_ms": float(np.min(total_ms)),
    }

    # Compare with original tracked npy
    orig_dir = SRC
    comparison = {}
    for name in NPY_NAMES:
        comparison[name] = compare_arrays(outputs / name, orig_dir / name)
    lane_rates = [comparison[n].get("lane_match_rate") for n in ("Ref_Lane_EV.npy", "Ref_Lane_SV4.npy")]
    comparison_summary = {
        "per_file": comparison,
        "lane_match_rate_ev": comparison["Ref_Lane_EV.npy"].get("lane_match_rate"),
        "lane_match_rate_sv4": comparison["Ref_Lane_SV4.npy"].get("lane_match_rate"),
    }

    # Hook meta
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

    # Trajectory figure from diagnostics X_State (global states)
    xstate = diag.get("X_State")
    if xstate is not None:
        fig, ax = plt.subplots(figsize=(10, 4))
        for car in range(6):
            xs = [float(xstate[i][car][0]) for i in range(len(xstate))]
            ys = [float(xstate[i][car][3]) for i in range(len(xstate))]
            ax.plot(xs, ys, label=f"Car {car}")
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.set_title("CASE 1 vehicle trajectories (global frame)")
        ax.legend(ncol=3, fontsize=8)
        fig.tight_layout()
        fig.savefig(figures / "trajectory.png", dpi=120)
        plt.close(fig)

    # Reference speed / lane figure
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(t, arr_to_float(np.load(outputs / "Ref_Speed_EV.npy", allow_pickle=True)), label="Ref_Speed_EV")
    axes[0].plot(t, arr_to_float(np.load(outputs / "Ref_Speed_SV4.npy", allow_pickle=True)), label="Ref_Speed_SV4")
    axes[0].set_ylabel("m/s")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(t, arr_to_float(np.load(outputs / "Ref_Lane_EV.npy", allow_pickle=True)), label="Ref_Lane_EV")
    axes[1].plot(t, arr_to_float(np.load(outputs / "Ref_Lane_SV4.npy", allow_pickle=True)), label="Ref_Lane_SV4")
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel("y [m]")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "reference_speed_lane.png", dpi=120)
    plt.close(fig)

    # Timing histogram
    import csv as _csv
    with open(run_dir / "timing.csv", newline="", encoding="utf-8") as f:
        rows = list(_csv.DictReader(f))
    step_ms = np.array([float(r["total_step_ms"]) for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(step_ms, bins=20, color="tab:blue")
    axes[0].set_xlabel("Step total time [ms]")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Per-step wall time")
    with open(run_dir / "solver_status.csv", newline="", encoding="utf-8") as f:
        srows = list(_csv.DictReader(f))
    sw = np.array([float(r["wall_ms"]) for r in srows])
    axes[1].hist(sw, bins=40, color="tab:orange")
    axes[1].set_xlabel("IPOPT call wall time [ms]")
    axes[1].set_title(f"IPOPT calls (n={len(sw)})")
    fig.tight_layout()
    fig.savefig(figures / "timing_histogram.png", dpi=120)
    plt.close(fig)

    # Original comparison figure
    orig_dir = SRC
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for name in ["Ref_Speed_EV.npy", "Ref_Speed_SV4.npy"]:
        new = arr_to_float(np.load(outputs / name, allow_pickle=True))
        orig = arr_to_float(np.load(orig_dir / name, allow_pickle=True))
        axes[0].plot(t, new, label=f"{name} (G0)")
        axes[0].plot(t, orig, "--", label=f"{name} (orig)")
    axes[0].legend(fontsize=7)
    axes[0].set_ylabel("m/s")
    axes[0].grid(True, alpha=0.3)
    for name in ["Ref_Lane_EV.npy", "Ref_Lane_SV4.npy"]:
        new = arr_to_float(np.load(outputs / name, allow_pickle=True))
        orig = arr_to_float(np.load(orig_dir / name, allow_pickle=True))
        axes[1].plot(t, new, label=f"{name} (G0)")
        axes[1].plot(t, orig, "--", label=f"{name} (orig)")
    axes[1].legend(fontsize=7)
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel("y [m]")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "comparison_original.png", dpi=120)
    plt.close(fig)


def write_summary(run_dir, run_id, seed, manifest, result):
    if "checks" not in result:
        lines = [
            f"# G0 CASE 1 复现运行摘要：{run_id}",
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
    lines.append(f"# G0 CASE 1 复现运行摘要：{run_id}")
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
    lines.append(f"- State_EV_LOC 形状 `{checks['state_ev_shape']}`，State_SV4 形状 `{checks['state_sv4_shape']}`")
    lines.append(f"- 全部输出有限（无 NaN/Inf）：`{checks['all_outputs_finite']}`")
    lines.append(f"- 诊断变量 X_State 长度：`{diag['xstate_len']}`，每步车辆数：`{diag['xstate_lengths']}`")
    lines.append(f"- Control_EV 长度：`{diag['control_ev_len']}`，形状：`{diag['control_ev_shapes']}`")
    lines.append("")
    lines.append("## 数值检查")
    lines.append("")
    lines.append(f"- MU 长度：`{diag['mu_len']}`，非负违规数：`{len(diag['mu_nonnegative_violations'])}`，归一化违规数：`{len(diag['mu_sum_violations'])}`，None 计数：`{diag['mu_none_count']}`")
    lines.append(f"- 方差非负违规数：`{len(diag['variance_nonnegative_violations'])}`，None 计数：`{diag['variance_none_count']}`")
    lines.append(f"- 占用 OCC_SV 无效项：`{len(diag['occ_invalid'])}`，None 计数：`{diag['occ_none_count']}`")
    lines.append("")
    lines.append("## IPOPT 求解状态")
    lines.append("")
    lines.append(f"- 总调用次数：`{solver['total_calls']}`，成功数：`{solver['success_count']}`，非成功数：`{solver['n_failures']}`，异常数：`{solver.get('n_exceptions')}`")
    lines.append(f"- 状态分布：`{json.dumps(solver['status_counts'], ensure_ascii=False)}`")
    lines.append(f"- 调用来源分布：`{json.dumps(solver['source_counts'], ensure_ascii=False)}`")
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
    lines.append("- `outputs/`：7 个 `.npy` 与 `diagnostics_archive.pkl`（未提交 Git）")
    lines.append("- `figures/`：诊断与对比 PNG（`Movie.mp4` 仅本地保存，未提交 Git）")
    lines.append("- `solver_status.csv`、`timing.csv`、`manifest.json`")
    lines.append("")
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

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

    # Verify copied source files are byte-identical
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

    # Environment snapshot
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
        # cell count and error outputs
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        errs = []
        for idx, c in enumerate(nb.cells):
            for out in c.get("outputs", []):
                if out.get("output_type") == "error":
                    errs.append({"cell": idx, "ename": out.get("ename"), "evalue": out.get("evalue")})
        notebook_ok = notebook_ok and len(errs) == 0
    else:
        errs = []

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

    # Package versions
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
            "K_sampling": 30, "epsilon": 0.8,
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
            and result.get("checks", {}).get("diagnostics", {}).get("variance_ok")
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
        "timing": result.get("timing", {}),
    }, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
