#!/usr/bin/env python3
"""Read-only quantitative audit script for G1 mathematical review.

Runs inside `/home/xfyai/miniforge3/envs/isa-mpc-py310/bin/python` without
modifying any files under `Implementation/`. Produces empirical counterexamples
and metrics for G1-01 through G1-14.
"""
import math
import os
import pickle
import sys
import numpy as np
from scipy.io import loadmat


def main() -> None:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    os.chdir(repo_root)

    # 1. Model_Parameters.mat structure
    mp = loadmat("Implementation/CASE_1_ISAMPC_SIM/Model_Parameters.mat")["Model_Parameters"][0, 0]
    print("=== 1. Model_Parameters.mat ===")
    for m in [f"m{i}" for i in range(7)]:
        fields = mp[m].dtype.names
        klon = mp[m]["K_set_lon"][0][0][0]
        klat = mp[m]["K_set_lat"][0][0][0] if "K_set_lat" in fields else None
        stdy = mp[m]["std_y"][0][0][0] if "std_y" in fields else None
        print(
            f"  {m}: len(K_set_lon)={len(klon)}, "
            f"len(K_set_lat)={len(klat) if klat is not None else None}, std_y={stdy}"
        )

    # 2. G1-01: Verify p_bar.append indentation bug on CASE 1 IAIMM_KF
    print("\n=== 2. G1-01: p_bar.append indentation bug ===")
    sys.path.insert(0, os.path.join(repo_root, "Implementation", "CASE_1_ISAMPC_SIM"))
    import casadi

    orig_solver = casadi.Opti.solver

    def _no_ma57(self, plugin, opts=None, *a, **kw):
        opts = dict(opts or {})
        if str(opts.get("ipopt.linear_solver", "")).lower() == "ma57":
            opts.pop("ipopt.linear_solver", None)
        return orig_solver(self, plugin, opts, *a, **kw)

    casadi.Opti.solver = _no_ma57

    from IAIMM_KF import IAIMM_KF
    from ISA_MPC import ISA_MPC

    models = [[mp[f"m{i}"]["Lon"][0][0][0], mp[f"m{i}"]["Lat"][0][0][0]] for i in range(7)]
    std_params = [
        [mp["m0"]["K_set_lon"][0][0][0], mp["m0"]["std_y"][0][0][0]],
        [mp["m1"]["K_set_lon"][0][0][0], mp["m1"]["K_set_lat"][0][0][0]],
        [mp["m2"]["K_set_lon"][0][0][0], mp["m2"]["K_set_lat"][0][0][0]],
        [mp["m3"]["K_set_lon"][0][0][0], mp["m3"]["std_y"][0][0][0]],
        [mp["m4"]["K_set_lon"][0][0][0], mp["m4"]["K_set_lat"][0][0][0]],
        [mp["m5"]["K_set_lon"][0][0][0], mp["m5"]["K_set_lat"][0][0][0]],
        [mp["m6"]["K_set_lon"][0][0][0], mp["m6"]["std_y"][0][0][0]],
    ]
    l_bound = [0, 3.75, 7.5, 11.25]
    l_center = [1.875, 5.625, 9.375]
    opts_sv = {
        "Ts": 0.32, "N": 25, "N_Lane": 3, "N_M": 7, "N_Car": 6,
        "L_Width": [3.75] * 3, "w_veh": 1.8, "l_veh": 4.3, "L_Bound": l_bound, "L_Center": l_center,
        "DSV": 6, "infinity": 100000, "SpeedLim": np.array([65 / 3.6, 90 / 3.6, 90 / 3.6]),
        "Q": np.diag([1, 0.5, 0.25, 0.1, 0.1, 0]), "R": np.diag([1, 1, 1]) * 1e-5,
        "Weight": np.array([0.1, 0.3, 0.1, 0.5]),
        "H": np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0]]),
        "Models": models, "std_parameters": std_params, "K_sampling": 30,
    }
    imm = IAIMM_KF(opts_sv)
    for lane_name, y_val, mu_prev in [
        ("Lane1 (m0,m1)", 1.875, np.array([0.5, 0.5, 0, 0, 0, 0, 0])),
        ("Lane2 (m2,m3,m4)", 5.625, np.array([0, 0, 0.3, 0.4, 0.3, 0, 0])),
        ("Lane3 (m5,m6)", 9.375, np.array([0, 0, 0, 0, 0, 0.5, 0.5])),
    ]:
        xh = [np.array([100.0, 20.0, 0.0, y_val, 0.0, 0.0]) if mu_prev[i] > 0 else None for i in range(7)]
        pk = [np.eye(6) * 2.0 if mu_prev[i] > 0 else None for i in range(7)]
        c, _, p_bar, _ = imm.Fusion_Prim_Speed(mu_prev, xh, y_val, y_val, pk)
        active = [i for i in range(7) if c[i] > 0]
        norms = {i: (None if p_bar[i] is None else round(float(np.linalg.norm(p_bar[i])), 4)) for i in active}
        print(f"  {lane_name}: len(p_bar)={len(p_bar)} (expected 7), active={active}, ||p_bar[active]||_F={norms}")

    # 3. G1-05/G1-08/G1-11: Bimodal AABB collapse & epsilon=1.0 crash
    print("\n=== 3. G1-08/G1-11: GMM_Model bimodal collapse & empty contour crash ===")
    opts_ev = {
        "index_EV": 5, "Ts": 0.32, "N": 25, "N_Lane": 3, "N_M": 7, "N_M_EV": 3, "N_Car": 6,
        "L_Center": l_center, "L_Bound": l_bound, "w_veh": 1.8, "l_veh": 4.3,
        "zeta_l": 0.5, "zeta_w": 0.5, "zeta_EV": 0.5, "Th_MPC": 1.5, "Th_QP": 2.0,
        "DSV": 6, "DEV": 8, "Dev": np.array([0.015, 1.8]),
        "K_Lon_EV": np.array([0.1029, 0.3423]), "K_Lat_EV": np.array([0.0984, 0.4656, 0.5417]),
        "l_f": 1.446, "l_r": 1.477, "SpeedLim": np.array([65 / 3.6, 90 / 3.6, 90 / 3.6]),
        "Weight": np.array([0.1, 0.3, 0.1, 0.5]), "H": opts_sv["H"], "infinity": 100000,
        "Models": models, "epsilon": 0.8, "Q1": 0.5, "Q2": 0.1, "Q3": 0.5, "Q4": 0.1,
        "Q5": 0.05, "Q6": 1.0, "Q7": 0.055,
    }
    mpc = ISA_MPC(opts_ev)
    x_nom = np.array([200.0, 200.0])
    y_nom = np.array([5.625, 9.375])
    x_var = np.array([1.0, 1.0])
    y_var = np.array([0.05, 0.05])
    mpro = np.array([0.5, 0.5])
    occ_bi = mpc.GMM_Model(x_nom, y_nom, x_var, y_var, mpro, 2)
    print(f"  Bimodal AABB: y_bar={occ_bi[1]:.3f}, Dy={occ_bi[3]:.3f}, y_span=[{occ_bi[1]-occ_bi[3]:.2f}, {occ_bi[1]+occ_bi[3]:.2f}]")
    mpc.epsilon = 1.0
    try:
        mpc.GMM_Model(x_nom, y_nom, x_var, y_var, mpro, 2)
        print("  epsilon=1.0: succeeded")
    except Exception as exc:
        print(f"  epsilon=1.0 crashed: {type(exc).__name__}: {exc}")

    # 4. MT_MPC slack rho & CASE 4 HighD prediction/coverage audit
    print("\n=== 4. G1-09/G1-14: Slack rho & CASE 4 HighD coverage ===")
    for cname in ["CASE_1", "CASE_2", "CASE_3", "CASE_4"]:
        pp = f"reproduction/{cname}/run_B_seed42_r1/outputs/diagnostics_archive.pkl"
        if not os.path.exists(pp):
            continue
        d = pickle.load(open(pp, "rb"))
        if "Control_EV" in d:
            arr = d["Control_EV"]
            rhos = np.concatenate([np.asarray(u)[0].ravel() for u in arr if u is not None])
            print(f"  {cname} slack rho: n={rhos.size}, frac(>1e-3)={np.mean(rhos > 1e-3):.4f}, p95={np.percentile(rhos, 95):.4f}m, max={np.max(rhos):.4f}m")
        else:
            print(f"  {cname} diag keys (no Control_EV): {sorted(d.keys())}")

    p4 = "reproduction/CASE_4/run_B_seed42_r1/outputs/diagnostics_archive.pkl"
    if os.path.exists(p4):
        d4 = pickle.load(open(p4, "rb"))
        sv_gt = np.load("reproduction/CASE_4/run_B_seed42_r1/outputs/State_SV.npy", allow_pickle=True)
        x_pre4 = d4.get("X_Pre")
        occ4 = d4.get("OCC_SV")
        if x_pre4 is not None:
            for h_eval in [1, 5, 10, 15]:
                errs = []
                for k in range(1, 28 - h_eval):
                    for sv in range(7):
                        px, py = x_pre4[k][sv][0, h_eval], x_pre4[k][sv][3, h_eval]
                        gx, gy = sv_gt[sv]["x"][k + h_eval], sv_gt[sv]["y"][k + h_eval]
                        errs.append(math.hypot(px - gx, py - gy))
                print(f"  CASE 4 MAP error h={h_eval:2d} ({h_eval*0.32:.2f}s): mean={np.mean(errs):.3f}m, p95={np.percentile(errs,95):.3f}m, max={np.max(errs):.3f}m (n={len(errs)})")
        if occ4 is not None:
            hits, tot = 0, 0
            by_h = {}
            for k in range(1, 28):
                for sv in range(7):
                    o = occ4[k][sv]
                    if o is None:
                        continue
                    for h in range(1, min(26, 28 - k)):
                        gx, gy = sv_gt[sv]["x"][k + h], sv_gt[sv]["y"][k + h]
                        xb, yb, dx, dy = o[0, h], o[1, h], o[2, h], o[3, h]
                        inside = int(abs(gx - xb) <= dx and abs(gy - yb) <= dy)
                        tot += 1
                        hits += inside
                        by_h.setdefault(h, [0, 0])
                        by_h[h][0] += inside
                        by_h[h][1] += 1
            print(f"  CASE 4 OCC_SV (eps=0.1) GT center coverage overall: {hits}/{tot} = {hits/max(tot,1):.4f}")
            for h in [1, 5, 10, 15, 20]:
                if h in by_h:
                    a, b = by_h[h]
                    print(f"    h={h:2d} ({h*0.32:.2f}s): {a}/{b} = {a/b:.4f}")


if __name__ == "__main__":
    main()
