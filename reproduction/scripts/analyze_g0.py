#!/usr/bin/env python3
"""Compare G0 CASE 1 runs and emit reproducibility/validation summary."""
import csv
import json
import pickle
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CASE_DIR = REPO / "reproduction" / "CASE_1"
SRC = REPO / "Implementation" / "CASE_1_ISAMPC_SIM"
RUNS = ["run_A_author_original", "run_B_seed42_r1", "run_B_seed42_r2"]
NPY_NAMES = [
    "t.npy", "State_EV_LOC.npy", "Ref_Speed_EV.npy", "Ref_Lane_EV.npy",
    "Ref_Speed_SV4.npy", "Ref_Lane_SV4.npy", "State_SV4.npy",
]
DIAG_KEYS = ["MU", "M", "X_State", "X_Pre", "X_Var", "Y_Var", "OCC_SV", "Control_EV", "Prio_List", "Ref_Speed_All"]


def arr_float(a):
    a = np.asarray(a)
    if a.dtype == object:
        out = []
        for x in a.flat:
            try:
                out.append(float(x))
            except Exception:
                out.append(np.nan)
        return np.array(out, dtype=float).reshape(a.shape)
    return a.astype(float)


def compare_values(a, b, path=""):
    """Recursive comparison returning equality and numeric difference stats."""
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
            fa, fb = arr_float(aa), arr_float(bb)
            parts = []
            for idx, (x, y) in enumerate(zip(aa.flat, bb.flat)):
                parts.append(compare_values(x, y, f"{path}[{idx}]"))
            all_eq = all(p["equal"] for p in parts)
            max_diff = max((p.get("max_abs_diff", 0.0) for p in parts), default=0.0)
            n_mis = sum(1 for p in parts if not p["equal"])
            return {
                "path": path,
                "equal": bool(all_eq),
                "max_abs_diff": float(max_diff),
                "n_mismatch": int(n_mis),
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
    for r in solver_rows:
        status_counts[r["return_status"]] = status_counts.get(r["return_status"], 0) + 1
    source_counts = {}
    for r in solver_rows:
        source_counts[r["source"]] = source_counts.get(r["source"], 0) + 1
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
        }
    solver = {
        "total_calls": len(solver_rows),
        "status_counts": status_counts,
        "source_counts": source_counts,
        "success_count": sum(1 for r in solver_rows if str(r["success"]).lower() in ("true", "1")),
        "n_failures": sum(1 for r in solver_rows if str(r["success"]).lower() not in ("true", "1") or r["return_status"] != "Solve_Succeeded"),
    }
    diag = {}
    pkl = d / "outputs" / "diagnostics_archive.pkl"
    if pkl.exists():
        with open(pkl, "rb") as f:
            diag = pickle.load(f)
    return {"manifest": manifest, "solver": solver, "timing": timing, "diag": diag, "dir": d}


def compare_runs(a, b):
    out = {}
    # npy files
    npy_cmp = {}
    for name in NPY_NAMES:
        pa, pb = a["dir"] / "outputs" / name, b["dir"] / "outputs" / name
        if pa.exists() and pb.exists():
            aa, bb = np.load(pa, allow_pickle=True), np.load(pb, allow_pickle=True)
            npy_cmp[name] = compare_values(aa, bb, name)
    out["npy"] = npy_cmp
    out["npy_all_exact_equal"] = all(v["equal"] for v in npy_cmp.values())
    # diagnostics
    diag_cmp = {}
    for key in DIAG_KEYS:
        if key in a["diag"] and key in b["diag"]:
            diag_cmp[key] = compare_values(a["diag"][key], b["diag"][key], key)
    out["diagnostics"] = diag_cmp
    out["diagnostics_all_exact_equal"] = all(v["equal"] for v in diag_cmp.values())
    # solver status per call
    sa = a["manifest"].get("result", {}).get("solver", {})
    sb = b["manifest"].get("result", {}).get("solver", {})
    out["solver_summary_equal"] = (
        sa.get("status_counts") == sb.get("status_counts")
        and sa.get("total_calls") == sb.get("total_calls")
        and sa.get("source_counts") == sb.get("source_counts")
    )
    return out


def main():
    loaded = {rid: load_run(rid) for rid in RUNS}
    summary = {"runs": {}, "comparisons": {}}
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
        }
    summary["comparisons"]["B1_vs_B2"] = compare_runs(loaded["run_B_seed42_r1"], loaded["run_B_seed42_r2"])
    summary["comparisons"]["A_vs_B1"] = compare_runs(loaded["run_A_author_original"], loaded["run_B_seed42_r1"])
    out_path = CASE_DIR / "comparison_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
