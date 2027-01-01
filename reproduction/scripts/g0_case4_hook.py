"""Non-invasive runtime hook for G0 CASE 4 reproduction.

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

PHASES = ("prediction_6_1", "mpc_6_2")
STEP_K = 27

HOOK = {
    "linear_solver_removed": False,
    "linear_solver_actual": "default",
    "solver_calls": [],
    "events": [],
    "phase": None,
    "phase_seen": [],
    "step_start": {p: {} for p in PHASES},
    "step_end": {p: {} for p in PHASES},
    "sort_count": {p: {} for p in PHASES},
    "sort_ms": {p: {} for p in PHASES},
    "final_ms": {p: {} for p in PHASES},
    "code_cell_count": 0,
    "wrapped_methods": set(),
    "rng_before": None,
    "rng_after": None,
    "seed": CONFIG.get("seed"),
    "hook_errors": [],
    "ignore_next_post_cell": True,
    "last_raw_cell": "",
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

# Headless compatibility: keep matplotlib usable in a headless kernel.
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
        "call_index", "phase", "step_k", "source", "function_name", "linear_solver",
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
        "phase", "step_k", "total_step_ms", "sort_ms",
        "imm_kf_final_ms", "isa_mpc_final_ms",
        "imm_kf_project_solver_ms", "isa_mpc_project_solver_ms",
        "isa_mpc_mt_solver_ms", "n_solver_calls",
    ]
    solver_sum = {}
    for c in HOOK["solver_calls"]:
        ph = c.get("phase")
        k = c.get("step_k")
        if ph in PHASES and isinstance(k, int):
            key = (ph, k)
            d = solver_sum.setdefault(key, {
                "imm_kf_project_solver_ms": 0.0,
                "isa_mpc_project_solver_ms": 0.0,
                "isa_mpc_mt_solver_ms": 0.0,
                "n_solver_calls": 0,
            })
            d["n_solver_calls"] += 1
            ms = float(c.get("wall_ms") or 0.0)
            src = c.get("source")
            if src == "IAIMM_KF.ProjectSpeed":
                d["imm_kf_project_solver_ms"] += ms
            elif src == "ISA_MPC.ProjectSpeed":
                d["isa_mpc_project_solver_ms"] += ms
            elif src == "ISA_MPC.MT_MPC":
                d["isa_mpc_mt_solver_ms"] += ms

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for phase in PHASES:
            for k in range(1, STEP_K + 1):
                s = HOOK["step_start"][phase].get(k)
                e = HOOK["step_end"][phase].get(k)
                total_ms = (e - s) * 1000.0 if (s is not None and e is not None) else ""
                ss = solver_sum.get((phase, k), {})
                row = {
                    "phase": phase,
                    "step_k": k,
                    "total_step_ms": round(total_ms, 4) if total_ms != "" else "",
                    "sort_ms": round(HOOK["sort_ms"][phase].get(k, 0.0), 4),
                    "imm_kf_final_ms": round(HOOK["final_ms"][phase].get(k, 0.0), 4) if phase == "prediction_6_1" else "",
                    "isa_mpc_final_ms": round(HOOK["final_ms"][phase].get(k, 0.0), 4) if phase == "mpc_6_2" else "",
                    "imm_kf_project_solver_ms": round(ss.get("imm_kf_project_solver_ms", 0.0), 4),
                    "isa_mpc_project_solver_ms": round(ss.get("isa_mpc_project_solver_ms", 0.0), 4),
                    "isa_mpc_mt_solver_ms": round(ss.get("isa_mpc_mt_solver_ms", 0.0), 4),
                    "n_solver_calls": ss.get("n_solver_calls", 0),
                }
                w.writerow(row)


def _write_hook_meta():
    agg = {}
    for c in HOOK["solver_calls"]:
        key = f"{c.get('phase')}|{c.get('source')}|{c.get('return_status')}"
        agg[key] = agg.get(key, 0) + 1
    meta = {
        "linear_solver_removed_ma57": HOOK["linear_solver_removed"],
        "linear_solver_actual": HOOK["linear_solver_actual"],
        "seed": HOOK["seed"],
        "rng_before": HOOK["rng_before"],
        "rng_after": HOOK["rng_after"],
        "n_solver_calls": len(HOOK["solver_calls"]),
        "solver_calls_by_phase_source_status": agg,
        "n_steps_started": {p: len(HOOK["step_start"][p]) for p in PHASES},
        "n_steps_ended": {p: len(HOOK["step_end"][p]) for p in PHASES},
        "code_cell_count": HOOK["code_cell_count"],
        "phase_seen": HOOK["phase_seen"],
        "hook_errors": HOOK["hook_errors"],
    }
    _write_json(os.path.join(RUN_DIR, "hook_meta.json"), meta)


def _find_caller():
    frame = inspect.currentframe()
    while frame is not None:
        fn = frame.f_code.co_filename
        if not fn.endswith("g0_case4_hook.py") and fn != "<string>":
            return frame
        frame = frame.f_back
    return None


def _find_step_k(start_frame):
    frame = start_frame
    while frame is not None:
        k = frame.f_locals.get("k")
        if isinstance(k, (int, np.integer)):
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
                    elif base == "ISA_MPC.py" and cfunc == "ProjectSpeed":
                        source = "ISA_MPC.ProjectSpeed"
                    elif base == "ISA_MPC.py" and cfunc == "Final_Return":
                        source = "ISA_MPC.MT_MPC"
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
                        "phase": HOOK.get("phase") or "unassigned",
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
def _wrap_sort_class(cls):
    if "notebook.Priority_Sort.Sort" in HOOK["wrapped_methods"]:
        return
    orig = cls.Sort

    def wrapper(self, *args, **kwargs):
        phase = HOOK.get("phase")
        k = None
        try:
            frame = inspect.currentframe().f_back
            if frame is not None:
                kk = frame.f_locals.get("k")
                if isinstance(kk, (int, np.integer)):
                    k = int(kk)
        except Exception:
            HOOK["hook_errors"].append(traceback.format_exc())
        t0 = time.perf_counter()
        res = None
        try:
            res = orig(self, *args, **kwargs)
        finally:
            t1 = time.perf_counter()
            ms = (t1 - t0) * 1000.0
            try:
                if phase in PHASES and k is not None and 1 <= k <= STEP_K:
                    cnt = HOOK["sort_count"][phase].get(k, 0) + 1
                    HOOK["sort_count"][phase][k] = cnt
                    if k not in HOOK["step_start"][phase]:
                        prev = HOOK["step_end"][phase].get(k - 1)
                        HOOK["step_start"][phase][k] = prev if prev is not None else t0
                    HOOK["sort_ms"][phase][k] = HOOK["sort_ms"][phase].get(k, 0.0) + ms
                    if phase == "prediction_6_1" and cnt >= 2:
                        HOOK["step_end"][phase][k] = t1
            except Exception:
                HOOK["hook_errors"].append(traceback.format_exc())
        return res

    cls.Sort = wrapper
    HOOK["wrapped_methods"].add("notebook.Priority_Sort.Sort")


def _wrap_final_class(cls, kind, key):
    if key in HOOK["wrapped_methods"]:
        return
    orig = getattr(cls, "Final_Return", None)
    if orig is None:
        return

    def wrapper(self, *args, **kwargs):
        phase = HOOK.get("phase")
        k = None
        if args and isinstance(args[0], (int, np.integer)):
            k = int(args[0])
        else:
            try:
                k = _find_step_k(inspect.currentframe().f_back)
            except Exception:
                k = None
        t0 = time.perf_counter()
        res = None
        try:
            res = orig(self, *args, **kwargs)
        finally:
            t1 = time.perf_counter()
            ms = (t1 - t0) * 1000.0
            try:
                if phase in PHASES and k is not None and 1 <= k <= STEP_K:
                    if k not in HOOK["step_start"][phase]:
                        prev = HOOK["step_end"][phase].get(k - 1)
                        HOOK["step_start"][phase][k] = prev if prev is not None else t0
                    HOOK["final_ms"][phase][k] = HOOK["final_ms"][phase].get(k, 0.0) + ms
                    HOOK["step_end"][phase][k] = t1
            except Exception:
                HOOK["hook_errors"].append(traceback.format_exc())
        return res

    setattr(cls, "Final_Return", wrapper)
    HOOK["wrapped_methods"].add(key)


def _apply_wrappers(ns):
    cls = ns.get("Priority_Sort")
    if cls is not None:
        _wrap_sort_class(cls)
    for mod_name, cls_name, key in [
        ("IAIMM_KF", "IAIMM_KF", "IAIMM_KF.Final_Return"),
        ("ISA_MPC", "ISA_MPC", "ISA_MPC.Final_Return"),
    ]:
        mod = sys.modules.get(mod_name)
        if mod is None:
            try:
                __import__(mod_name)
                mod = sys.modules.get(mod_name)
            except Exception:
                mod = None
        if mod is not None:
            c = getattr(mod, cls_name, None)
            if c is not None:
                _wrap_final_class(c, key.split(".")[-1], key)


DIAG_KEYS = [
    "V0", "V1", "V2", "V3", "V4", "V5", "V6", "SVs",
    "X_State", "X_Hat", "X_Pre", "X_Pre_EV", "X_Po_All",
    "Y", "Y_EV", "MU", "M", "MU_EV", "M_EV",
    "Ref_Speed", "Ref_Lane", "Ref_Speed_EV", "Ref_Lane_EV",
    "Ref_Speed_All", "Ref_Speed_All_EV",
    "X_State_EV_LOC", "X_State_EV_GLO", "Trajectory_EV_LOC", "OCC_SV",
    "P", "X_Var", "Y_Var", "Prio_List", "Prio_List_EV",
    "R", "miuR", "Q", "H", "t", "State_EV_LOC",
    "K_N", "Ts", "N", "N_Car", "epsilon", "index_EV",
    "x_0_EV_glo", "x_0_EV_loc",
]


def _write_diagnostics(ns, final=False):
    data = {}
    missing = []
    for key in DIAG_KEYS:
        if key in ns:
            data[key] = ns[key]
        else:
            missing.append(key)
    out_dir = os.path.join(RUN_DIR, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "diagnostics_archive.pkl"), "wb") as f:
        pickle.dump(data, f)
    if final:
        if missing:
            HOOK["hook_errors"].append("missing diagnostics keys: " + ",".join(missing))
        _write_hook_meta()


# ---- IPython pre/post-cell hooks ----
try:
    ip = get_ipython()  # noqa: F821

    def _pre_run_cell(info):
        try:
            raw = getattr(info, "raw_cell", "") or ""
            if "CONFIG = _g0_json" in raw or "_g0_hook_path" in raw:
                HOOK["phase"] = None
                return
            phase = None
            if ("IMM_KF =  IAIMM_KF" in raw) or (
                "IAIMM_KF(Params" in raw and "for k in range(1, K_N)" in raw
            ):
                phase = "prediction_6_1"
            elif ("MPC =  ISA_MPC" in raw) or (
                "ISA_MPC(Params" in raw and "for k in range(1, K_N)" in raw
            ):
                phase = "mpc_6_2"
            elif "Initial_EV = Initialization_EV" in raw:
                phase = "init_6_2"
            HOOK["phase"] = phase
            HOOK["last_raw_cell"] = raw
            if phase is not None:
                HOOK["phase_seen"].append(phase)
        except Exception:
            HOOK["hook_errors"].append(traceback.format_exc())

    def _post_run_cell(result):
        try:
            if HOOK.get("ignore_next_post_cell"):
                HOOK["ignore_next_post_cell"] = False
                return
            HOOK["code_cell_count"] += 1
            ns = ip.user_ns
            _apply_wrappers(ns)
            phase = HOOK.get("phase")
            if phase in PHASES:
                for k in range(1, STEP_K + 1):
                    if k in HOOK["step_start"][phase] and k not in HOOK["step_end"][phase]:
                        HOOK["step_end"][phase][k] = time.perf_counter()
                _write_solver_csv()
                _write_timing_csv()
                _write_hook_meta()
            HOOK["phase"] = None
            final = "State_SV.npy" in HOOK.get("last_raw_cell", "")
            if HOOK["code_cell_count"] >= 9 or final:
                if final:
                    try:
                        st = np.random.get_state()
                        HOOK["rng_after"] = {
                            "bit_generator": st[0],
                            "pos": int(st[2]),
                            "has_gauss": int(st[3]),
                            "cached_gaussian": float(st[4]),
                            "state_sha256": hashlib.sha256(np.asarray(st[1], dtype=np.uint32).tobytes()).hexdigest(),
                        }
                    except Exception:
                        HOOK["rng_after"] = {"error": traceback.format_exc()}
                _write_diagnostics(ns, final=final)
        except Exception:
            HOOK["hook_errors"].append(traceback.format_exc())

    ip.events.register("pre_run_cell", _pre_run_cell)
    ip.events.register("post_run_cell", _post_run_cell)
except Exception:
    HOOK["hook_errors"].append("ipython event registration failed: " + traceback.format_exc())
