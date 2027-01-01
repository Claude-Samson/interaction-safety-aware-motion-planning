#!/usr/bin/env python3
"""Aggregate G0 CASE 3 runs, verify B1/B2 determinism, and emit summaries."""
import csv
import datetime as dt
import hashlib
import json
import pickle
import subprocess
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CASE_DIR = REPO / "reproduction" / "CASE_3"
RUN_IDS = ["run_A_author_original", "run_B_seed42_r1", "run_B_seed42_r2"]
NPY_NAMES = [
    "t.npy",
    "State_EV_LOC_Small_Eps.npy",
    "State_EV_LOC_Large_Eps.npy",
    "State_EV_LOC_Determini.npy",
    "Ref_Speed_EV_Small_Eps.npy",
    "Ref_Speed_EV_Large_Eps.npy",
    "Ref_Speed_EV_Determini.npy",
    "Ref_Lane_EV_Small_Eps.npy",
    "Ref_Lane_EV_Large_Eps.npy",
    "Ref_Lane_EV_Determini.npy",
    "State_SV4.npy",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO).decode().strip()


def load_run(run_id):
    run_dir = CASE_DIR / run_id
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    result = manifest.get("result", {})
    return run_dir, manifest, result


def bitwise_compare(run1, run2):
    out = {"npy_sha256_equal": {}, "npy_arrays_bitwise_equal": {}, "all_npy_equal": True}
    for name in NPY_NAMES:
        p1 = CASE_DIR / run1 / "outputs" / name
        p2 = CASE_DIR / run2 / "outputs" / name
        h1, h2 = sha256_file(p1), sha256_file(p2)
        eq = h1 == h2
        out["npy_sha256_equal"][name] = eq
        a1 = np.load(p1, allow_pickle=True)
        a2 = np.load(p2, allow_pickle=True)
        if a1.shape != a2.shape:
            arr_eq = False
        elif a1.dtype == object or a2.dtype == object:
            arr_eq = bool(np.array_equal(a1.astype(str), a2.astype(str)))
        else:
            arr_eq = bool(np.array_equal(a1, a2))
        out["npy_arrays_bitwise_equal"][name] = arr_eq
        out["all_npy_equal"] = out["all_npy_equal"] and eq and arr_eq

    # Compare diagnostics hook records and key arrays.
    d1 = pickle.load(open(CASE_DIR / run1 / "outputs" / "diagnostics_archive.pkl", "rb"))
    d2 = pickle.load(open(CASE_DIR / run2 / "outputs" / "diagnostics_archive.pkl", "rb"))
    hook1, hook2 = d1.get("_hook", {}), d2.get("_hook", {})
    out["rng_before_equal"] = hook1.get("rng_before") == hook2.get("rng_before")
    out["rng_after_equal"] = hook1.get("rng_after") == hook2.get("rng_after")
    out["driver_draws_equal"] = hook1.get("driver_draws") == hook2.get("driver_draws")
    out["driver_triggers_equal"] = hook1.get("driver_triggers") == hook2.get("driver_triggers")
    out["cam_triggers_equal"] = hook1.get("cam_triggers") == hook2.get("cam_triggers")
    diag_keys = [
        "State_EV_LOC_Small_Eps", "State_EV_LOC_Large_Eps", "State_EV_LOC_Determini",
        "Ref_Speed_EV_Small_Eps", "Ref_Speed_EV_Large_Eps", "Ref_Speed_EV_Determini",
        "Ref_Lane_EV_Small_Eps", "Ref_Lane_EV_Large_Eps", "Ref_Lane_EV_Determini",
        "State_SV_4", "True_State_LC", "X_State_EV_LOC", "X_State_EV_GLO",
    ]
    diag_eq = {}
    for key in diag_keys:
        v1, v2 = d1.get(key), d2.get(key)
        try:
            eq = bool(np.array_equal(np.asarray(v1, dtype=object), np.asarray(v2, dtype=object)))
        except Exception:
            eq = v1 == v2
        diag_eq[key] = eq
    out["diagnostics_arrays_equal"] = diag_eq
    out["all_diagnostics_arrays_equal"] = all(diag_eq.values())

    # Solver status distributions must match.
    m1 = json.loads((CASE_DIR / run1 / "manifest.json").read_text())
    m2 = json.loads((CASE_DIR / run2 / "manifest.json").read_text())
    s1, s2 = m1["result"]["solver"], m2["result"]["solver"]
    out["solver_status_counts_equal"] = s1["status_counts"] == s2["status_counts"]
    out["solver_source_counts_equal"] = s1["source_counts"] == s2["source_counts"]
    out["solver_epsilon_counts_equal"] = s1["epsilon_status_counts"] == s2["epsilon_status_counts"]
    out["solver_failure_steps_equal"] = s1["failure_steps"] == s2["failure_steps"]

    out["bitwise_equal"] = bool(
        out["all_npy_equal"]
        and out["rng_after_equal"]
        and out["driver_draws_equal"]
        and out["driver_triggers_equal"]
        and out["cam_triggers_equal"]
        and out["all_diagnostics_arrays_equal"]
        and out["solver_status_counts_equal"]
        and out["solver_source_counts_equal"]
        and out["solver_epsilon_counts_equal"]
        and out["solver_failure_steps_equal"]
    )
    out["rng_before_note"] = (
        "rng_before is captured before seed injection (OS entropy); for seeded runs it is "
        "expected to differ and is not part of the determinism criterion."
    )
    return out


def compact_run(run_id, manifest, result):
    checks = result.get("checks", {})
    diag = checks.get("diagnostics", {})
    timing = result.get("timing", {})
    solver = result.get("solver", {})
    return {
        "run_id": run_id,
        "seed": manifest.get("random_seed"),
        "passed": manifest.get("passed"),
        "notebook_cells_executed_ok": manifest.get("notebook_cells_executed_ok"),
        "total_wall_seconds": manifest.get("total_wall_seconds"),
        "notebook_execution_seconds": manifest.get("notebook_execution_seconds"),
        "copy_verified_byte_identical": manifest.get("copy_verified_byte_identical"),
        "hook_meta": manifest.get("hook_meta"),
        "checks_summary": {
            "all_outputs_finite": checks.get("all_outputs_finite"),
            "time_array_ok": checks.get("time_array_ok"),
            "state_shapes_ok": checks.get("state_shapes_ok"),
            "state_shapes": checks.get("state_shapes"),
            "mu_nonneg_ok": diag.get("mu_nonneg_ok"),
            "mu_normalized_ok": diag.get("mu_normalized_ok"),
            "mu_vectors_checked": diag.get("mu_vectors_checked"),
            "variance_ok": diag.get("variance_ok"),
            "variance_arrays_checked": diag.get("variance_arrays_checked"),
            "occ_ok": diag.get("occ_ok"),
            "occ_arrays_checked": diag.get("occ_arrays_checked"),
            "xstate_len": diag.get("xstate_len"),
            "control_ev_len": diag.get("control_ev_len"),
            "control_ev_shapes": diag.get("control_ev_shapes"),
            "epsilon_values": diag.get("epsilon_values"),
            "k_b": diag.get("k_b"),
            "k_c": diag.get("k_c"),
            "cam_trigger_count": diag.get("cam_trigger_count"),
            "cam_trigger_steps_range": diag.get("cam_trigger_steps_range"),
            "cam_trigger_steps_ok": diag.get("cam_trigger_steps_ok"),
            "driver_draw_count": diag.get("driver_draw_count"),
            "driver_trigger_count": diag.get("driver_trigger_count"),
            "driver_trigger_steps_range": diag.get("driver_trigger_steps_range"),
            "driver_trigger_steps_ok": diag.get("driver_trigger_steps_ok"),
            "driver_draw_steps_match_triggers": diag.get("driver_draw_steps_match_triggers"),
        },
        "movies": manifest.get("movies"),
        "solver": {
            "total_calls": solver.get("total_calls"),
            "success_count": solver.get("success_count"),
            "n_failures": solver.get("n_failures"),
            "n_exceptions": solver.get("n_exceptions"),
            "status_counts": solver.get("status_counts"),
            "source_counts": solver.get("source_counts"),
            "source_epsilon_counts": solver.get("source_epsilon_counts"),
            "epsilon_status_counts": solver.get("epsilon_status_counts"),
            "failure_sources": solver.get("failure_sources"),
            "failure_steps": solver.get("failure_steps"),
        },
        "timing": {
            "n_steps": timing.get("n_steps"),
            "steps_recorded": timing.get("steps_recorded"),
            "total_ms": timing.get("total_ms"),
            "mean_ms": timing.get("mean_ms"),
            "p50_ms": timing.get("p50_ms"),
            "p95_ms": timing.get("p95_ms"),
            "p99_ms": timing.get("p99_ms"),
            "max_ms": timing.get("max_ms"),
            "min_ms": timing.get("min_ms"),
            "columns": timing.get("columns"),
        },
        "comparison_original": result.get("comparison_original"),
    }


def main():
    runs = {}
    manifests = {}
    results = {}
    for run_id in RUN_IDS:
        run_dir, manifest, result = load_run(run_id)
        manifests[run_id] = manifest
        results[run_id] = result
        runs[run_id] = compact_run(run_id, manifest, result)

    b_compare = bitwise_compare("run_B_seed42_r1", "run_B_seed42_r2")

    impl_status = git("status", "--short", "Implementation/")
    impl_diff = git("diff", "Implementation/")

    all_passed = all(manifests[r].get("passed") for r in RUN_IDS)

    summary = {
        "generated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "repo": "Claude-Samson/interaction-safety-aware-motion-planning",
        "branch": git("branch", "--show-current"),
        "head_sha": git("rev-parse", "HEAD"),
        "implementation_clean": {
            "git_status_short_empty": impl_status == "",
            "git_diff_empty": impl_diff == "",
        },
        "all_runs_passed": all_passed,
        "runs": runs,
        "run_B1_vs_B2": b_compare,
    }
    (CASE_DIR / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    key_metrics = {
        "run_A_total_wall_seconds": runs["run_A_author_original"]["total_wall_seconds"],
        "run_B1_total_wall_seconds": runs["run_B_seed42_r1"]["total_wall_seconds"],
        "run_B2_total_wall_seconds": runs["run_B_seed42_r2"]["total_wall_seconds"],
        "solver_total_calls": {r: runs[r]["solver"]["total_calls"] for r in RUN_IDS},
        "solver_status_counts": {r: runs[r]["solver"]["status_counts"] for r in RUN_IDS},
        "solver_source_counts": {r: runs[r]["solver"]["source_counts"] for r in RUN_IDS},
        "solver_source_epsilon_counts": runs["run_B_seed42_r1"]["solver"]["source_epsilon_counts"],
        "timing_total_ms": {r: runs[r]["timing"]["total_ms"] for r in RUN_IDS},
        "timing_stats_run_A": {
            k: runs["run_A_author_original"]["timing"][k]
            for k in ("mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms")
        },
        "timing_stats_run_B1": {
            k: runs["run_B_seed42_r1"]["timing"][k]
            for k in ("mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms")
        },
        "comparison_original_run_A": {
            name: {
                "max_abs_diff": v.get("max_abs_diff"),
                "rmse": v.get("rmse"),
                "lane_match_rate": v.get("lane_match_rate"),
            }
            for name, v in runs["run_A_author_original"]["comparison_original"]["per_file"].items()
        },
        "comparison_original_run_B1": {
            name: {
                "max_abs_diff": v.get("max_abs_diff"),
                "rmse": v.get("rmse"),
                "lane_match_rate": v.get("lane_match_rate"),
            }
            for name, v in runs["run_B_seed42_r1"]["comparison_original"]["per_file"].items()
        },
    }

    done = {
        "status": "completed" if all_passed else "failed",
        "runs": RUN_IDS,
        "report_path": "reproduction/G0_CASE3_REPRODUCTION_REPORT.md",
        "run_B1_vs_B2_bitwise_equal": b_compare["bitwise_equal"],
        "all_runs_passed": all_passed,
        "implementation_clean": summary["implementation_clean"],
        "key_metrics": key_metrics,
        "comparison_summary_path": "reproduction/CASE_3/comparison_summary.json",
    }
    (CASE_DIR / ".wave2_done.json").write_text(
        json.dumps(done, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    print(json.dumps({
        "all_runs_passed": all_passed,
        "run_B1_vs_B2_bitwise_equal": b_compare["bitwise_equal"],
        "implementation_clean": summary["implementation_clean"],
        "key_metrics": key_metrics,
    }, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
