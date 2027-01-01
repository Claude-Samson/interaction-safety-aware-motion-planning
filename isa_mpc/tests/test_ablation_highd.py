"""End-to-end HighD CASE 4 & Synthetic 4-way ablation integration tests."""

from __future__ import annotations

import numpy as np

from isa_mpc.eval.ablation_runner import run_all_ablations
from isa_mpc.eval.highd_loader import load_case4_highd_tracks
from isa_mpc.uncertainty.calibration import TemperatureScaler


def test_highd_loader_reads_all_seven_tracks_cleanly() -> None:
    tracks = load_case4_highd_tracks()
    assert len(tracks) == 7
    for tr in tracks:
        assert len(tr.states) == 28
        assert tr.gt_xy.shape == (28, 2)
        assert np.all(np.isfinite(tr.gt_xy))


def test_temperature_scaler_improves_overconfident_nll() -> None:
    # Synthetic overconfident predictions (high logit on wrong class 30% of time)
    rng = np.random.default_rng(0)
    n = 200
    targets = rng.integers(0, 3, size=n)
    logits = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        if i % 3 == 0:
            logits[i, (targets[i] + 1) % 3] = 5.0
        else:
            logits[i, targets[i]] = 5.0
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)

    rows = np.arange(n)
    nll_before = -float(np.mean(np.log(np.clip(probs[rows, targets], 1e-12, 1.0))))
    scaler = TemperatureScaler()
    tau = scaler.fit(np.log(np.clip(probs, 1e-12, 1.0)), targets)
    cal = scaler.calibrate_probs(probs)
    nll_after = -float(np.mean(np.log(np.clip(cal[rows, targets], 1e-12, 1.0))))
    assert tau > 1.0
    assert nll_after < nll_before


def test_four_way_ablations_reduce_false_safe_rate() -> None:
    report = run_all_ablations()
    by_key = {(r["benchmark"], r["ablation_name"]): r for r in report["ablations"]}

    for bench in ("HighD_CASE4_Offline", "Synthetic_Fault_And_Disagreement"):
        nn_only = by_key[(bench, "NN Only")]
        fb = by_key[(bench, "NN + IMM Fallback")]
        full = by_key[(bench, "NN + IMM + Conservative Reachability")]
        assert nn_only["n_samples"] > 0
        # Adding IMM fallback and conservative reachability/union MUST strictly lower false-safe rate
        assert fb["false_safe_rate"] < nn_only["false_safe_rate"]
        assert full["false_safe_rate"] <= fb["false_safe_rate"]
        assert full["gt_coverage_95"] > nn_only["gt_coverage_95"]
        assert full["latency_p95_ms"] < 50.0  # Well below 100 ms target for Python single-agent Layer 1

    cal = report["temperature_calibration_highd"]
    assert cal["mode_nll_after"] <= cal["mode_nll_before"] + 1e-6
