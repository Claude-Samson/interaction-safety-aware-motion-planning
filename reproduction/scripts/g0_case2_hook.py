"""Non-invasive runtime hook for G0 CASE 2 (SC-MPC) reproduction.

Executed inside the Jupyter kernel before any notebook cell. It never edits
algorithm code; it only wraps CasADi Opti solver configuration / to_function
callables and timing boundaries, and records diagnostics into the run dir.
"""
import os
import sys
import time
import json
import csv
import pickle
import hashlib
import traceback
import inspect

import numpy as np

CONFIG = globals()["CONFIG"]
RUN_DIR = CONFIG["run_dir"]
WORKDIR = CONFIG["workdir"]

HOOK = {
    "linear_solver_removed": False,
    "linear_solver_actual": "default",
    "solver_calls": [],
    "events": [],
    "step_start": {},
    "step_end": {},
    "code_cell_count": 0,
    "wrapped_methods": set(),
    "rng_before": None,
    "seed": CONFIG.get("seed"),
    "hook_errors": [],
    "ignore_next_post_cell": True,
}

# Capture initial NumPy RNG state summary (before any seeding).
try:
    st = np.random.get_state()
    HOOK["rng_before"] = {
        "bit_generator": st[0],
        "pos": int(st[2]),
        "has_gauss": int(st[3]),
        "cached_gaussian": float(st[4]),
        "state_sha256": hashlib.sha256(np.asarray(st[1], dtype=np.uint32).tobytes()).hexdigest(),
    }
except Exception:
    HOOK["rng_before"] = {"error": traceback.format_exc()}

if CONFIG.get("seed") is not None:
    np.random.seed(int(CONFIG["seed"]))

# Headless compatibility: original Cell 2 calls `%matplotlib auto`, which in a
# headless kernel can fail resolving the default backend. Map only `auto` to
# IPython's `inline` backend; Cell 16 already uses `%matplotlib inline`.
try:
    from IPython.core.interactiveshell import InteractiveShell
    _orig_enable_matplotlib = InteractiveShell.enable_matplotlib

    def _patched_enable_matplotlib(self, gui=None):
        if gui in (None, "auto"):
            gui = "inline"
        return _orig_enable_matplotlib(self, gui)

    InteractiveShell.enable_matplotlib = _patched_enable_matplotlib
    HOOK["matplotlib_auto_patched"] = True
except Exception:
    HOOK["hook_errors"].append("matplotlib auto patch failed: " + traceback.format_exc())


def _write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def _write_solver_csv():
    path = os.path.join(RUN_DIR, "solver_status.csv")
    fields = [
        "call_index", "step_k", "source", "function_name", "linear_solver",
        "return_status", "success", "iter_count", "unified_return_status",
        "wall_ms", "error",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in HOOK["solver_calls"]:
            w.writerow({k: row.get(k, "") for k in fields})


def _write_timing_csv():
    path = os.path.join(RUN_DIR, "timing.csv")
    fields = [
        "step_k", "sort_ms", "imm_kf_final_ms", "ca_final_ms", "sc_mpc_final_ms",
        "sc_mpc_occ_ms", "sc_mpc_project_solver_ms", "sc_mpc_mt_solver_ms",
        "sc_mpc_opt_solver_ms", "imm_kf_project_solver_ms", "total_step_ms",
        "n_solver_calls",
    ]
    agg = {k: {f: 0.0 for f in fields} for k in range(1, 100)}
    for k in agg:
        agg[k]["step_k"] = k
    for ev in HOOK["events"]:
        kind, k, ms = ev["kind"], ev["k"], ev["ms"]
        if k not in agg:
            continue
        if kind == "sort":
            agg[k]["sort_ms"] += ms
        elif kind == "imm_kf_final":
            agg[k]["imm_kf_final_ms"] += ms
        elif kind == "ca_final":
            agg[k]["ca_final_ms"] += ms
        elif kind == "sc_mpc_final":
            agg[k]["sc_mpc_final_ms"] += ms
        elif kind == "sc_mpc_occ":
            agg[k]["sc_mpc_occ_ms"] += ms
    for c in HOOK["solver_calls"]:
        k = c.get("step_k")
        if k in agg:
            agg[k]["n_solver_calls"] += 1
            ms = float(c.get("wall_ms") or 0)
            if c.get("source") == "SC_MPC.ProjectSpeed":
                agg[k]["sc_mpc_project_solver_ms"] += ms
                agg[k]["sc_mpc_opt_solver_ms"] += ms
            elif c.get("source") == "SC_MPC.MT_MPC":
                agg[k]["sc_mpc_mt_solver_ms"] += ms
                agg[k]["sc_mpc_opt_solver_ms"] += ms
            elif c.get("source") == "IAIMM_KF.ProjectSpeed":
                agg[k]["imm_kf_project_solver_ms"] += ms
    for k in range(1, 100):
        s, e = HOOK["step_start"].get(k), HOOK["step_end"].get(k)
        if s is not None and e is not None:
            agg[k]["total_step_ms"] = (e - s) * 1000.0
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for k in range(1, 100):
            w.writerow(agg[k])


def _write_hook_meta():
    meta = {
        "linear_solver_removed_ma57": HOOK["linear_solver_removed"],
        "linear_solver_actual": HOOK["linear_solver_actual"],
        "seed": HOOK["seed"],
        "rng_before": HOOK["rng_before"],
        "matplotlib_auto_patched": HOOK.get("matplotlib_auto_patched", False),
        "n_solver_calls": len(HOOK["solver_calls"]),
        "n_steps_started": len(HOOK["step_start"]),
        "n_steps_ended": len(HOOK["step_end"]),
        "code_cell_count": HOOK["code_cell_count"],
        "hook_errors": HOOK["hook_errors"],
    }
    _write_json(os.path.join(RUN_DIR, "hook_meta.json"), meta)


def _find_caller():
    frame = inspect.currentframe()
    # walk out of hook wrappers
    while frame is not None:
        fn = frame.f_code.co_filename
        if not fn.endswith("g0_case2_hook.py") and fn != "<string>":
            return frame
        frame = frame.f_back
    return None


def _find_step_k(start_frame, skip_names=()):
    """Walk outward to find the simulation step k in 1..99.

    Some wrapped methods (e.g. ScenarioObstacleRealization) have their own
    loop variable `k` in 0..N; skip those frames so we do not capture it.
    """
    frame = start_frame
    while frame is not None:
        fn = frame.f_code.co_filename
        cname = frame.f_code.co_name
        if not fn.endswith("g0_case2_hook.py") and cname not in skip_names:
            k = frame.f_locals.get("k")
            if isinstance(k, (int, np.integer)) and 1 <= int(k) <= 99:
                return int(k)
        frame = frame.f_back
    return None


# ---- Patch CasADi Opti.solver: remove ma57 if requested (README fallback) ----
try:
    import casadi

    _orig_opti_solver = casadi.Opti.solver

    def _patched_opti_solver(self, plugin, opts=None, *args, **kwargs):
        opts = dict(opts or {})
        ls = opts.get("ipopt.linear_solver")
        if ls is not None and str(ls).lower() == "ma57":
            opts.pop("ipopt.linear_solver", None)
            HOOK["linear_solver_removed"] = True
            HOOK["linear_solver_actual"] = "mumps (ma57 removed per README fallback)"
        return _orig_opti_solver(self, plugin, opts, *args, **kwargs)

    casadi.Opti.solver = _patched_opti_solver

    _orig_to_function = casadi.Opti.to_function

    def _patched_to_function(self, name, inputs, outputs, *args, **kwargs):
        fn = _orig_to_function(self, name, inputs, outputs, *args, **kwargs)

        def wrapped(*fargs, **fkwargs):
            t0 = time.perf_counter()
            err = None
            res = None
            try:
                res = fn(*fargs, **fkwargs)
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                wall_ms = (time.perf_counter() - t0) * 1000.0
                try:
                    caller = _find_caller()
                    cfile = caller.f_code.co_filename if caller else ""
                    cfunc = caller.f_code.co_name if caller else ""
                    base = os.path.basename(cfile)
                    if base == "Initialization_EV.py" and cfunc == "Initialization_MPC":
                        source = "Initialization_EV"
                    elif base == "IAIMM_KF.py" and cfunc == "ProjectSpeed":
                        source = "IAIMM_KF.ProjectSpeed"
                    elif base == "SC_MPC.py" and cfunc == "ProjectSpeed":
                        source = "SC_MPC.ProjectSpeed"
                    elif base == "SC_MPC.py" and cfunc == "Final_Return":
                        source = "SC_MPC.MT_MPC"
                    else:
                        source = f"UNKNOWN:{base}:{cfunc}"
                    step_k = _find_step_k(caller) if caller else None
                    st = {}
                    try:
                        st = fn.stats()
                    except Exception:
                        st = {}
                    HOOK["solver_calls"].append({
                        "call_index": len(HOOK["solver_calls"]) + 1,
                        "step_k": step_k,
                        "source": source,
                        "function_name": str(name),
                        "linear_solver": HOOK["linear_solver_actual"],
                        "return_status": st.get("return_status", ""),
                        "success": st.get("success", ""),
                        "iter_count": st.get("iter_count", ""),
                        "unified_return_status": st.get("unified_return_status", ""),
                        "wall_ms": round(wall_ms, 4),
                        "error": err or "",
                    })
                except Exception:
                    HOOK["hook_errors"].append(traceback.format_exc())
            return res

        wrapped.__wrapped__ = fn
        return wrapped

    casadi.Opti.to_function = _patched_to_function
except Exception:
    HOOK["hook_errors"].append("casadi patch failed: " + traceback.format_exc())


# ---- Timing wrappers applied lazily after cells define/import classes ----
def _wrap_method(cls, method_name, kind, key, skip_names=()):
    if key in HOOK["wrapped_methods"]:
        return
    orig = getattr(cls, method_name, None)
    if orig is None:
        return

    def wrapper(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig(self, *args, **kwargs)
        finally:
            ms = (time.perf_counter() - t0) * 1000.0
            try:
                k = None
                if args and isinstance(args[0], (int, np.integer)) and 1 <= int(args[0]) <= 99:
                    k = int(args[0])
                if k is None:
                    k = _find_step_k(inspect.currentframe().f_back, skip_names=skip_names)
                HOOK["events"].append({"kind": kind, "k": k, "ms": ms})
            except Exception:
                HOOK["hook_errors"].append(traceback.format_exc())

    setattr(cls, method_name, wrapper)
    HOOK["wrapped_methods"].add(key)


def _wrap_sort(ns):
    cls = ns.get("Priority_Sort")
    if cls is None or "notebook.Priority_Sort.Sort" in HOOK["wrapped_methods"]:
        return
    orig = cls.Sort

    def wrapper(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig(self, *args, **kwargs)
        finally:
            ms = (time.perf_counter() - t0) * 1000.0
            try:
                frame = inspect.currentframe().f_back
                k = frame.f_locals.get("k")
                if isinstance(k, (int, np.integer)) and 1 <= int(k) <= 99:
                    k = int(k)
                    now = time.perf_counter()
                    if k not in HOOK["step_start"]:
                        HOOK["step_start"][k] = now
                        if k > 1 and (k - 1) in HOOK["step_start"] and (k - 1) not in HOOK["step_end"]:
                            HOOK["step_end"][k - 1] = now
                    HOOK["events"].append({"kind": "sort", "k": k, "ms": ms})
            except Exception:
                HOOK["hook_errors"].append(traceback.format_exc())

    cls.Sort = wrapper
    HOOK["wrapped_methods"].add("notebook.Priority_Sort.Sort")


def _apply_wrappers(ns):
    _wrap_sort(ns)
    for mod_name, cls_name, method_name, kind, skip_names in [
        ("IAIMM_KF", "IAIMM_KF", "Final_Return", "imm_kf_final", ()),
        ("CAM", "CAM", "Final_Return", "ca_final", ()),
        ("SC_MPC", "SC_MPC", "Final_Return", "sc_mpc_final", ()),
        ("SC_MPC", "SC_MPC", "ScenarioObstacleRealization", "sc_mpc_occ",
         ("ScenarioObstacleRealization", "SamplingGeneration")),
    ]:
        mod = sys.modules.get(mod_name)
        if mod is None:
            try:
                __import__(mod_name)
                mod = sys.modules.get(mod_name)
            except Exception:
                mod = None
        if mod is not None:
            cls = getattr(mod, cls_name, None)
            if cls is not None:
                _wrap_method(cls, method_name, kind, f"{mod_name}.{method_name}", skip_names=skip_names)


def _close_step_99():
    if 99 in HOOK["step_start"] and 99 not in HOOK["step_end"]:
        HOOK["step_end"][99] = time.perf_counter()


def _write_diagnostics(ns):
    keys = [
        "MU", "M", "X_State", "X_Pre", "OCC_SV", "Control_EV", "Prio_List",
        "Ref_Speed_All", "X_Hat", "P", "Y", "Ref_Speed", "Ref_Lane",
        "X_State_EV_LOC", "X_State_EV_GLO", "Trajectory_EV_LOC", "X_Po_All",
    ]
    core = ["MU", "X_State", "OCC_SV", "Control_EV", "Prio_List", "Ref_Speed_All"]
    data = {}
    missing = []
    for key in keys:
        if key in ns:
            data[key] = ns[key]
        else:
            missing.append(key)
    out_dir = os.path.join(RUN_DIR, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "diagnostics_archive.pkl"), "wb") as f:
        pickle.dump(data, f)
    HOOK["diagnostics_missing"] = missing
    missing_core = [k for k in core if k in missing]
    if missing_core:
        HOOK["hook_errors"].append("missing core diagnostics keys: " + ",".join(missing_core))
    _write_hook_meta()


# ---- IPython post-cell hook ----
try:
    ip = get_ipython()  # noqa: F821

    def _post_run_cell(result):
        try:
            if HOOK.get("ignore_next_post_cell"):
                HOOK["ignore_next_post_cell"] = False
                return
            HOOK["code_cell_count"] += 1
            ns = ip.user_ns
            _apply_wrappers(ns)
            if HOOK["code_cell_count"] == 6:
                _close_step_99()
                _write_solver_csv()
                _write_timing_csv()
                _write_hook_meta()
            if HOOK["code_cell_count"] >= 9:
                _close_step_99()
                _write_solver_csv()
                _write_timing_csv()
                _write_diagnostics(ns)
        except Exception:
            HOOK["hook_errors"].append(traceback.format_exc())

    ip.events.register("post_run_cell", _post_run_cell)
except Exception:
    HOOK["hook_errors"].append("ipython event registration failed: " + traceback.format_exc())
