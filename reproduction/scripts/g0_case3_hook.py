"""Non-invasive runtime hook for G0 CASE 3 reproduction.

Executed inside the Jupyter kernel before any notebook cell. It never edits
algorithm code; it only wraps CasADi Opti solver configuration / to_function
callables, timing boundaries, and records diagnostics into the run dir.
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
    "linear_solver_removed_count": 0,
    "linear_solver_actual": "default",
    "solver_calls": [],
    "events": [],
    "step_start": {},
    "step_end": {},
    "code_cell_count": 0,
    "wrapped_methods": set(),
    "rng_before": None,
    "rng_after": None,
    "seed": CONFIG.get("seed"),
    "hook_errors": [],
    "ignore_next_post_cell": True,
    "driver_draws": [],
    "driver_triggers": [],
    "cam_triggers": [],
}

EPSILON_INDEX = {0.1: 0, 0.4: 1, 1.0: 2}


def _rng_summary():
    st = np.random.get_state()
    return {
        "bit_generator": st[0],
        "pos": int(st[2]),
        "has_gauss": int(st[3]),
        "cached_gaussian": float(st[4]),
        "state_sha256": hashlib.sha256(np.asarray(st[1], dtype=np.uint32).tobytes()).hexdigest(),
    }


# Capture initial NumPy RNG state summary (before any seeding).
try:
    HOOK["rng_before"] = _rng_summary()
except Exception:
    HOOK["rng_before"] = {"error": traceback.format_exc()}

if CONFIG.get("seed") is not None:
    np.random.seed(int(CONFIG["seed"]))

# Headless compatibility: original Cell 2 calls `%matplotlib auto`, which in a
# headless kernel can fail resolving the default backend. Map only `auto` to
# IPython's `inline` backend; Cells 17/19/21 already use `%matplotlib inline`.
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
        "call_index", "step_k", "source", "epsilon", "epsilon_index",
        "function_name", "linear_solver", "return_status", "success",
        "iter_count", "unified_return_status", "wall_ms", "error",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in HOOK["solver_calls"]:
            w.writerow({k: row.get(k, "") for k in fields})


def _write_timing_csv():
    path = os.path.join(RUN_DIR, "timing.csv")
    fields = [
        "step_k", "sort_ms", "imm_kf_final_ms", "ca_final_ms", "driver_final_ms",
        "isa_mpc_final_ms", "isa_mpc_eps0_final_ms", "isa_mpc_eps1_final_ms",
        "isa_mpc_eps2_final_ms", "isa_mpc_project_solver_ms",
        "isa_mpc_mt_solver_ms", "imm_kf_project_solver_ms",
        "isa_mpc_eps0_solver_ms", "isa_mpc_eps1_solver_ms",
        "isa_mpc_eps2_solver_ms", "total_step_ms", "n_solver_calls",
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
        elif kind == "driver_final":
            agg[k]["driver_final_ms"] += ms
        elif kind == "isa_mpc_final":
            agg[k]["isa_mpc_final_ms"] += ms
            eps_i = ev.get("epsilon_index")
            if eps_i in (0, 1, 2):
                agg[k][f"isa_mpc_eps{eps_i}_final_ms"] += ms
    for c in HOOK["solver_calls"]:
        k = c.get("step_k")
        if k in agg:
            agg[k]["n_solver_calls"] += 1
            src = c.get("source")
            wall = float(c.get("wall_ms") or 0)
            eps_i = c.get("epsilon_index")
            if src == "ISA_MPC.ProjectSpeed":
                agg[k]["isa_mpc_project_solver_ms"] += wall
            elif src == "ISA_MPC.MT_MPC":
                agg[k]["isa_mpc_mt_solver_ms"] += wall
            elif src == "IAIMM_KF.ProjectSpeed":
                agg[k]["imm_kf_project_solver_ms"] += wall
            if src in ("ISA_MPC.ProjectSpeed", "ISA_MPC.MT_MPC") and eps_i in (0, 1, 2):
                agg[k][f"isa_mpc_eps{eps_i}_solver_ms"] += wall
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
        "linear_solver_removed_count": HOOK["linear_solver_removed_count"],
        "linear_solver_actual": HOOK["linear_solver_actual"],
        "seed": HOOK["seed"],
        "rng_before": HOOK["rng_before"],
        "rng_after": HOOK["rng_after"],
        "n_solver_calls": len(HOOK["solver_calls"]),
        "n_steps_started": len(HOOK["step_start"]),
        "n_steps_ended": len(HOOK["step_end"]),
        "code_cell_count": HOOK["code_cell_count"],
        "n_driver_draws": len(HOOK["driver_draws"]),
        "n_driver_triggers": len(HOOK["driver_triggers"]),
        "n_cam_triggers": len(HOOK["cam_triggers"]),
        "hook_errors": HOOK["hook_errors"],
    }
    _write_json(os.path.join(RUN_DIR, "hook_meta.json"), meta)


def _find_caller():
    frame = inspect.currentframe()
    while frame is not None:
        fn = frame.f_code.co_filename
        if not fn.endswith("g0_case3_hook.py") and fn != "<string>":
            return frame
        frame = frame.f_back
    return None


def _find_step_k(start_frame):
    frame = start_frame
    while frame is not None:
        k = frame.f_locals.get("k")
        if isinstance(k, (int, np.integer)) and 1 <= int(k) <= 99:
            return int(k)
        frame = frame.f_back
    return None


def _find_epsilon(start_frame):
    frame = start_frame
    while frame is not None:
        eps = frame.f_locals.get("epsilon")
        if isinstance(eps, (int, float, np.floating, np.integer)):
            val = float(eps)
            for key in EPSILON_INDEX:
                if abs(val - key) < 1e-9:
                    return key, EPSILON_INDEX[key]
        frame = frame.f_back
    return None, None


def _in_notebook_frame(start_frame):
    """True if the call chain includes a frame holding K_set_lon_driver."""
    frame = start_frame
    while frame is not None:
        if "K_set_lon_driver" in frame.f_locals:
            return frame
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
            HOOK["linear_solver_removed_count"] += 1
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
                    elif base == "ISA_MPC.py" and cfunc == "ProjectSpeed":
                        source = "ISA_MPC.ProjectSpeed"
                    elif base == "ISA_MPC.py" and cfunc == "Final_Return":
                        source = "ISA_MPC.MT_MPC"
                    else:
                        source = f"UNKNOWN:{base}:{cfunc}"
                    step_k = _find_step_k(caller) if caller else None
                    eps_val, eps_idx = (None, None)
                    if source in ("ISA_MPC.ProjectSpeed", "ISA_MPC.MT_MPC"):
                        eps_val, eps_idx = _find_epsilon(caller) if caller else (None, None)
                    st = {}
                    try:
                        st = fn.stats()
                    except Exception:
                        st = {}
                    HOOK["solver_calls"].append({
                        "call_index": len(HOOK["solver_calls"]) + 1,
                        "step_k": step_k,
                        "source": source,
                        "epsilon": eps_val if eps_val is not None else "",
                        "epsilon_index": eps_idx if eps_idx is not None else "",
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


# ---- Patch np.random.randint to log the notebook's driver gain draw ----
try:
    _orig_randint = np.random.randint

    def _patched_randint(*args, **kwargs):
        out = _orig_randint(*args, **kwargs)
        try:
            caller = inspect.currentframe().f_back
            base = os.path.basename(caller.f_code.co_filename) if caller else ""
            if base not in {
                "IAIMM_KF.py", "ISA_MPC.py", "CAM.py", "Driver_Model.py",
                "Initialization_EV.py", "Initialization_SV.py", "g0_case3_hook.py",
            }:
                nb_frame = _in_notebook_frame(caller)
                if nb_frame is not None:
                    k = nb_frame.f_locals.get("k")
                    HOOK["driver_draws"].append({
                        "k": int(k) if isinstance(k, (int, np.integer)) else None,
                        "random_index": int(out),
                        "rng_after": _rng_summary(),
                    })
        except Exception:
            HOOK["hook_errors"].append(traceback.format_exc())
        return out

    np.random.randint = _patched_randint
except Exception:
    HOOK["hook_errors"].append("np.random.randint patch failed: " + traceback.format_exc())


# ---- Timing / trigger wrappers applied lazily after cells define/import classes ----
def _wrap_method(cls, method_name, kind, key, special=None):
    if key in HOOK["wrapped_methods"]:
        return
    orig = getattr(cls, method_name, None)
    if orig is None:
        return

    def wrapper(self, *args, **kwargs):
        t0 = time.perf_counter()
        res = None
        try:
            res = orig(self, *args, **kwargs)
            return res
        finally:
            ms = (time.perf_counter() - t0) * 1000.0
            try:
                k = args[0] if args and isinstance(args[0], (int, np.integer)) else _find_step_k(inspect.currentframe().f_back)
                if isinstance(k, (int, np.integer)) and 1 <= int(k) <= 99:
                    k = int(k)
                    ev = {"kind": kind, "k": k, "ms": ms}
                    if special is not None:
                        special(ev, args, kwargs, res)
                    HOOK["events"].append(ev)
            except Exception:
                HOOK["hook_errors"].append(traceback.format_exc())

    setattr(cls, method_name, wrapper)
    HOOK["wrapped_methods"].add(key)


def _special_isa_mpc(ev, args, kwargs, res):
    eps = args[9] if len(args) >= 10 else kwargs.get("epsilon")
    try:
        val = float(eps)
        for key in EPSILON_INDEX:
            if abs(val - key) < 1e-9:
                ev["epsilon"] = key
                ev["epsilon_index"] = EPSILON_INDEX[key]
                break
    except Exception:
        pass


def _special_cam(ev, args, kwargs, res):
    car_index = args[3] if len(args) >= 4 else kwargs.get("car_index")
    ev["car_index"] = int(car_index) if car_index is not None else None
    HOOK["cam_triggers"].append({"k": ev["k"], "car_index": ev.get("car_index")})


def _special_driver(ev, args, kwargs, res):
    k_lon = args[2] if len(args) >= 3 else kwargs.get("K_Lon")
    k_lat = args[3] if len(args) >= 4 else kwargs.get("K_Lat")
    try:
        k_lon = np.asarray(k_lon).tolist()
    except Exception:
        k_lon = str(k_lon)
    try:
        k_lat = np.asarray(k_lat).tolist()
    except Exception:
        k_lat = str(k_lat)
    HOOK["driver_triggers"].append({
        "k": ev["k"], "K_Lon": k_lon, "K_Lat": k_lat, "rng_after": _rng_summary(),
    })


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
    for mod_name, cls_name, method_name, kind, special in [
        ("IAIMM_KF", "IAIMM_KF", "Final_Return_Simulator", "imm_kf_final", None),
        ("IAIMM_KF", "IAIMM_KF", "Final_Return_Predictor", "imm_kf_final", None),
        ("CAM", "CAM", "Final_Return", "ca_final", _special_cam),
        ("Driver_Model", "Driver_Model", "Final_Return", "driver_final", _special_driver),
        ("ISA_MPC", "ISA_MPC", "Final_Return", "isa_mpc_final", _special_isa_mpc),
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
                _wrap_method(cls, method_name, kind, f"{mod_name}.{method_name}", special)


def _close_step_99():
    if 99 in HOOK["step_start"] and 99 not in HOOK["step_end"]:
        HOOK["step_end"][99] = time.perf_counter()


def _write_diagnostics(ns):
    keys = [
        "MU", "M", "X_State", "X_Pre", "P", "Y", "X_Hat", "X_Po_All",
        "X_Var", "Y_Var", "OCC_SV", "Control_EV", "Prio_List",
        "Ref_Speed", "Ref_Lane", "Ref_Speed_All",
        "X_State_EV_LOC", "X_State_EV_GLO", "Trajectory_EV_LOC",
        "True_State_LC",
        "State_EV_LOC_Small_Eps", "State_EV_LOC_Large_Eps", "State_EV_LOC_Determini",
        "Ref_Speed_EV_Small_Eps", "Ref_Speed_EV_Large_Eps", "Ref_Speed_EV_Determini",
        "Ref_Lane_EV_Small_Eps", "Ref_Lane_EV_Large_Eps", "Ref_Lane_EV_Determini",
        "State_SV_0", "State_SV_1", "State_SV_2", "State_SV_3", "State_SV_4",
        "Snap_Small_Eps", "Snap_Large_Eps", "Snap_Determini",
        "Alpha_Small_Eps", "Alpha_Large_Eps", "Alpha_Determini",
        "Epsilon", "k_b", "k_c", "t",
    ]
    data = {}
    missing = []
    for key in keys:
        if key in ns:
            data[key] = ns[key]
        else:
            missing.append(key)
    try:
        HOOK["rng_after"] = _rng_summary()
    except Exception:
        HOOK["rng_after"] = {"error": traceback.format_exc()}
    data["_hook"] = {
        "rng_before": HOOK["rng_before"],
        "rng_after": HOOK["rng_after"],
        "seed": HOOK["seed"],
        "driver_draws": HOOK["driver_draws"],
        "driver_triggers": HOOK["driver_triggers"],
        "cam_triggers": HOOK["cam_triggers"],
        "linear_solver_removed_ma57": HOOK["linear_solver_removed"],
        "linear_solver_removed_count": HOOK["linear_solver_removed_count"],
        "n_solver_calls": len(HOOK["solver_calls"]),
        "n_steps_started": len(HOOK["step_start"]),
        "n_steps_ended": len(HOOK["step_end"]),
        "hook_errors": HOOK["hook_errors"],
    }
    out_dir = os.path.join(RUN_DIR, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "diagnostics_archive.pkl"), "wb") as f:
        pickle.dump(data, f)
    _write_hook_meta()
    if missing:
        HOOK["hook_errors"].append("missing diagnostics keys: " + ",".join(missing))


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
            # Code cell 6 is the simulation loop (Cell 12 in the notebook).
            if HOOK["code_cell_count"] == 6:
                _close_step_99()
                _write_solver_csv()
                _write_timing_csv()
                _write_hook_meta()
            # Code cell 11 is the final save cell (Cell 23 in the notebook).
            if HOOK["code_cell_count"] >= 11:
                _close_step_99()
                _write_solver_csv()
                _write_timing_csv()
                _write_diagnostics(ns)
        except Exception:
            HOOK["hook_errors"].append(traceback.format_exc())

    ip.events.register("post_run_cell", _post_run_cell)
except Exception:
    HOOK["hook_errors"].append("ipython event registration failed: " + traceback.format_exc())
