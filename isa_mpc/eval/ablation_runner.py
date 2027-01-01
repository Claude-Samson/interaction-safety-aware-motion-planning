"""Four-way core ablation runner for Bayesian Interaction Prediction Core v0.1.

Runs the 4 mandatory ablations defined in BAYESIAN_INTERACTION_SAFETY_ARCHITECTURE.md:
1. ``NN Only``
2. ``Bayesian IMM Only``
3. ``NN + IMM Fallback``
4. ``NN + IMM + Conservative Reachability``

Evaluates both HighD CASE 4 (ID452..ID459, read-only) and synthetic fault/disagreement
scenarios, outputting accuracy, NLL, Brier, ECE, GT Coverage @ 95%, False-safe Rate,
arbitration status distribution, and per-step latency P50/P95/P99/Max (ms).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
import time
from typing import Callable, Optional, Sequence

import numpy as np

from isa_mpc.eval.highd_loader import load_case4_highd_tracks
from isa_mpc.eval.synthetic_scenarios import (
    SyntheticScenario,
    _make_nn_prediction,
    build_synthetic_benchmark_scenarios,
)
from isa_mpc.interfaces.config import DisagreementConfig, IMMConfig, ReachableConfig
from isa_mpc.interfaces.contracts import (
    AgentPrediction,
    AgentState,
    BehaviorMode,
    ConfidenceSemantics,
    PredictionSource,
    PredictionStatus,
)
from isa_mpc.prediction.disagreement import DisagreementMonitor
from isa_mpc.prediction.dual_path_engine import DualPathPredictionEngine
from isa_mpc.prediction.imm_filter import BayesianIMMFilter
from isa_mpc.prediction.neural_adapter import InputQualityChecker, ReplayNeuralAdapter
from isa_mpc.prediction.reachable_fallback import KinematicReachableFallback
from isa_mpc.uncertainty.calibration import (
    SampleEvalMetrics,
    TemperatureScaler,
    compute_ece,
    evaluate_prediction_against_gt,
)


@dataclass(frozen=True)
class AblationSummary:
    benchmark: str
    ablation_name: str
    n_samples: int
    min_ade_m: float
    min_fde_m: float
    map_ade_m: float
    map_fde_m: float
    nll: float
    brier_score: float
    ece: float
    gt_coverage_95: float
    false_safe_rate: float
    status_counts: dict[str, int]
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    latency_max_ms: float


def _nn_only_predict(
    adapter: ReplayNeuralAdapter,
    checker: InputQualityChecker,
    state: AgentState,
    history: Sequence[AgentState],
    dt: float,
    horizon_steps: int,
) -> AgentPrediction:
    raw = adapter.predict(state, history)
    ok, reason = checker.check(raw, state.agent_id, now=state.timestamp)
    if ok and raw is not None:
        return raw
    tgrid = np.arange(horizon_steps + 1, dtype=np.float64) * dt
    return AgentPrediction(
        agent_id=state.agent_id,
        prediction_timestamp=state.timestamp,
        valid_until_timestamp=state.timestamp + dt,
        time_grid=tgrid,
        coordinate_frame=state.coordinate_frame,
        prediction_source=PredictionSource.NEURAL,
        prediction_status=PredictionStatus.INVALID,
        confidence_semantics=ConfidenceSemantics.UNCALIBRATED_SCORE,
        modes=(),
        failure_reason=reason,
    )


def _aggregate_metrics(
    benchmark: str,
    ablation_name: str,
    samples: list[SampleEvalMetrics],
    status_counts: dict[str, int],
    latencies_ms: list[float],
) -> AblationSummary:
    tot_cov = sum(s.gt_covered_steps for s in samples)
    tot_steps = sum(s.total_eval_steps for s in samples)
    cov = tot_cov / max(tot_steps, 1)
    ece = compute_ece(
        [s.top_confidence for s in samples],
        [s.top_correct for s in samples],
    )
    lat = np.asarray(latencies_ms, dtype=np.float64)
    return AblationSummary(
        benchmark=benchmark,
        ablation_name=ablation_name,
        n_samples=len(samples),
        min_ade_m=round(float(np.mean([s.min_ade for s in samples])), 4),
        min_fde_m=round(float(np.mean([s.min_fde for s in samples])), 4),
        map_ade_m=round(float(np.mean([s.map_ade for s in samples])), 4),
        map_fde_m=round(float(np.mean([s.map_fde for s in samples])), 4),
        nll=round(float(np.mean([s.nll for s in samples])), 4),
        brier_score=round(float(np.mean([s.brier_score for s in samples])), 4),
        ece=round(float(ece), 4),
        gt_coverage_95=round(float(cov), 4),
        false_safe_rate=round(float(1.0 - cov), 4),
        status_counts=status_counts,
        latency_p50_ms=round(float(np.percentile(lat, 50)), 4),
        latency_p95_ms=round(float(np.percentile(lat, 95)), 4),
        latency_p99_ms=round(float(np.percentile(lat, 99)), 4),
        latency_max_ms=round(float(np.max(lat)), 4),
    )


def _evaluate_ablation_on_scenarios(
    benchmark_name: str,
    ablation_name: str,
    scenarios: list[SyntheticScenario],
    imm_cfg: IMMConfig,
    dis_cfg: DisagreementConfig,
    reach_cfg: ReachableConfig,
    eval_horizon: int = 15,
) -> AblationSummary:
    samples: list[SampleEvalMetrics] = []
    status_counts: dict[str, int] = {}
    latencies_ms: list[float] = []

    for sc in scenarios:
        imm = BayesianIMMFilter(imm_cfg, rng=np.random.default_rng(42))
        adapter = ReplayNeuralAdapter(sc.nn_predictor_fn)
        checker = InputQualityChecker(max_age_s=dis_cfg.max_nn_latency_s)
        monitor = DisagreementMonitor(dis_cfg)
        reachable = KinematicReachableFallback(reach_cfg)

        if ablation_name == "NN + IMM Fallback":
            engine = DualPathPredictionEngine(
                imm_filter=imm,
                nn_adapter=adapter,
                monitor=monitor,
                reachable=reachable,
                quality_checker=checker,
                enable_reachable_fallback=False,
                enable_disagreement_union=False,
            )
        elif ablation_name == "NN + IMM + Conservative Reachability":
            engine = DualPathPredictionEngine(
                imm_filter=imm,
                nn_adapter=adapter,
                monitor=monitor,
                reachable=reachable,
                quality_checker=checker,
                enable_reachable_fallback=True,
                enable_disagreement_union=True,
            )
        else:
            engine = None

        history: list[AgentState] = []
        n_frames = len(sc.states)
        for k, st in enumerate(sc.states):
            t0 = time.perf_counter()
            if ablation_name == "NN Only":
                pred = _nn_only_predict(adapter, checker, st, history, imm_cfg.dt, imm_cfg.horizon_steps)
            elif ablation_name == "Bayesian IMM Only":
                pred = imm.update_and_predict(st)
            else:
                assert engine is not None
                pred = engine.step(st, history, now=st.timestamp)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            history.append(st)

            st_key = pred.prediction_status.value
            status_counts[st_key] = status_counts.get(st_key, 0) + 1

            # Evaluate from k >= 2 (after IMM warmup) where at least 5 future GT steps exist
            rem = n_frames - 1 - k
            if k >= 2 and rem >= 5:
                h_use = min(eval_horizon, rem)
                gt_future = sc.gt_xy[k + 1 : k + 1 + h_use]
                samples.append(evaluate_prediction_against_gt(pred, gt_future))

    return _aggregate_metrics(benchmark_name, ablation_name, samples, status_counts, latencies_ms)


def _build_highd_scenarios(
    case4_dir: str,
    dt: float = 0.32,
    horizon_steps: int = 25,
) -> list[SyntheticScenario]:
    """Wrap HighD CASE 4 tracks into SyntheticScenario with a realistic baseline NN + 15% fault rate."""
    tracks = load_case4_highd_tracks(case4_dir=case4_dir, dt=dt)
    scenarios: list[SyntheticScenario] = []
    for t_idx, tr in enumerate(tracks):
        def make_nn(track_idx: int):
            def _nn(state: AgentState, _hist: Sequence[AgentState]) -> Optional[AgentPrediction]:
                # Deterministic 15% NN dropout injection (frames 10..13 on odd tracks) to stress fallback
                if track_idx % 2 == 1 and 10 <= state.frame_id <= 13:
                    return None
                return _make_nn_prediction(
                    state,
                    dt=dt,
                    horizon_steps=horizon_steps,
                    mode_id=BehaviorMode.LANE_KEEPING,
                    ax_const=float(np.clip(state.ax, -2.0, 2.0)),
                    y_target=state.y,
                    sigma_pos_base=0.35,
                )
            return _nn

        scenarios.append(
            SyntheticScenario(
                name=f"HighD_{tr.agent_id}",
                description=f"HighD CASE 4 offline track {tr.agent_id}",
                states=tr.states,
                gt_xy=tr.gt_xy,
                nn_predictor_fn=make_nn(t_idx),
                expected_fault_frames=(10, 11, 12, 13) if t_idx % 2 == 1 else (),
            )
        )
    return scenarios


def run_all_ablations(
    case4_dir: str = "Implementation/CASE_4_ISAMPC_HDDATA_SIM",
    eval_horizon: int = 15,
) -> dict[str, object]:
    """Run all 4 mandatory ablations on both HighD CASE 4 and Synthetic Fault Benchmarks."""
    imm_cfg_synth = IMMConfig(dt=0.32, horizon_steps=25, rng_seed=42)
    # HighD CASE 4 actual Autobahn lane geometry & unrestricted speed limits (CASE_4/main.ipynb Cell 8)
    imm_cfg_highd = IMMConfig(
        dt=0.32,
        horizon_steps=25,
        lane_bounds=(0.0, 4.0, 7.56, 11.3),
        lane_centers=(2.0, 5.78, 9.43),
        speed_limits=(None, None, None),
        rng_seed=42,
    )
    dis_cfg = DisagreementConfig(
        js_divergence_threshold=0.45,
        traj_l2_threshold_m=2.5,
        mahalanobis_threshold=3.0,
        ood_fallback_threshold=0.45,
    )
    reach_cfg = ReachableConfig(dt=0.32, horizon_steps=25)

    ablation_names = [
        "NN Only",
        "Bayesian IMM Only",
        "NN + IMM Fallback",
        "NN + IMM + Conservative Reachability",
    ]

    highd_scenarios = _build_highd_scenarios(
        case4_dir=case4_dir, dt=imm_cfg_highd.dt, horizon_steps=imm_cfg_highd.horizon_steps
    )
    synth_scenarios = build_synthetic_benchmark_scenarios(
        dt=imm_cfg_synth.dt, horizon_steps=imm_cfg_synth.horizon_steps
    )

    results: list[dict[str, object]] = []
    for bench_name, sc_list, cfg_use in [
        ("HighD_CASE4_Offline", highd_scenarios, imm_cfg_highd),
        ("Synthetic_Fault_And_Disagreement", synth_scenarios, imm_cfg_synth),
    ]:
        for ab_name in ablation_names:
            summary = _evaluate_ablation_on_scenarios(
                bench_name, ab_name, sc_list, cfg_use, dis_cfg, reach_cfg, eval_horizon=eval_horizon
            )
            results.append(asdict(summary))

    # Also evaluate post-hoc TemperatureScaler calibration on IMM mode beliefs over HighD
    imm_probs_all: list[np.ndarray] = []
    oracle_targets: list[int] = []
    for sc in highd_scenarios:
        imm = BayesianIMMFilter(imm_cfg_highd, rng=np.random.default_rng(42))
        n_frames = len(sc.states)
        for k, st in enumerate(sc.states):
            pred = imm.update_and_predict(st)
            rem = n_frames - 1 - k
            if k >= 2 and rem >= 5:
                h_use = min(eval_horizon, rem)
                gt_future = sc.gt_xy[k + 1 : k + 1 + h_use]
                ades = [
                    float(np.mean(np.linalg.norm(m.pos_2d_mean()[1 : h_use + 1] - gt_future, axis=-1)))
                    for m in pred.modes
                ]
                probs = np.array([m.probability for m in pred.modes], dtype=np.float64)
                imm_probs_all.append(probs)
                oracle_targets.append(int(np.argmin(ades)))

    probs_arr = np.vstack(imm_probs_all)
    tgt_arr = np.asarray(oracle_targets, dtype=np.int64)
    rows = np.arange(probs_arr.shape[0])
    nll_before = -float(np.mean(np.log(np.clip(probs_arr[rows, tgt_arr], 1e-12, 1.0))))
    ece_before = compute_ece(
        np.max(probs_arr, axis=1),
        (np.argmax(probs_arr, axis=1) == tgt_arr).astype(np.float64),
    )
    scaler = TemperatureScaler()
    tau_opt = scaler.fit(np.log(np.clip(probs_arr, 1e-12, 1.0)), tgt_arr)
    cal_probs = scaler.calibrate_probs(probs_arr)
    nll_after = -float(np.mean(np.log(np.clip(cal_probs[rows, tgt_arr], 1e-12, 1.0))))
    ece_after = compute_ece(
        np.max(cal_probs, axis=1),
        (np.argmax(cal_probs, axis=1) == tgt_arr).astype(np.float64),
    )

    return {
        "ablations": results,
        "temperature_calibration_highd": {
            "n_samples": int(probs_arr.shape[0]),
            "optimal_temperature": round(tau_opt, 4),
            "mode_nll_before": round(nll_before, 4),
            "mode_nll_after": round(nll_after, 4),
            "ece_before": round(ece_before, 4),
            "ece_after": round(ece_after, 4),
        },
        "scope_note": "HighD 仅作为原始交通轨迹离线对照基线，不代表 49 t 半挂卡车实车验证。",
    }


def main() -> None:
    report = run_all_ablations()
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
