#!/usr/bin/env python3
"""End-to-end demonstration and invariant checks for distributed array
beamforming learning built on :mod:`stridequay.beamforming`.

Run from the repository root::

    python3 -B beam_example.py

Prints a JSON report.  Every claim from the task specification is checked:

* per-bin complex weights with exact target-direction unit response;
* the constrained ridge objective has the closed-form optimum;
* reconstruction MSE on reference-bearing mixed frames;
* analytic gradients (mixed spectra direct + calibration spectra through the
  solver) agree with central finite differences;
* three different frame-to-endpoint partitions reproduce the centralized
  loss, weights and assembled local gradients;
* exchanged cell count is invariant when the frame count grows while
  F, M and K stay fixed;
* the stridequay ``windows`` framing bridge feeds a DFT and the pipeline runs.
"""
from __future__ import annotations

import json
import sys

from stridequay import beamforming as bf


def _max_abs_diff(a: bf.ComplexTensor, b: bf.ComplexTensor) -> float:
    return max(abs(x - y) for x, y in zip(a.data, b.data))


def run_demo() -> dict:
    report: dict = {"scenario": {}, "checks": {}}
    failures: list[str] = []

    def check(name: str, ok: bool, detail: dict | float) -> None:
        report["checks"][name] = {"passed": bool(ok), "detail": detail}
        if not ok:
            failures.append(name)

    # ------------------------------------------------------------------
    # 1. Deterministic spectral scenario: calibration noise + mixed frames
    # ------------------------------------------------------------------
    cfg = dict(bins=6, channels=4, cal_frames=48, mix_frames=16,
               lam=0.35, seed=2026)
    sc = bf.make_scenario(**cfg)
    report["scenario"] = sc["config"]
    F, M, K = cfg["bins"], cfg["channels"], 3

    model = bf.learn_weights(sc["calibration"], sc["steering"], cfg["lam"])
    constraint = model.constraint_residual()
    check("unit_response", constraint < 1e-12,
          {"max_abs_aHw_minus_1": constraint})

    # KKT / closed-form optimum identity per bin
    kkt_worst = 0.0
    objective_worst = 0.0
    for fit in model.fits:
        aw = bf.cmat_vec(fit.A, fit.w)
        kkt_worst = max(kkt_worst,
                        max(abs(aw[m] - (1.0 / fit.denom) * fit.a[m])
                            for m in range(M)))
        direct = bf.cdot_ah(fit.w, bf.cmat_vec(fit.A, fit.w)).real
        objective_worst = max(objective_worst, abs(direct - fit.objective))
    check("closed_form_optimality", kkt_worst < 1e-12 and objective_worst < 1e-12,
          {"kkt_residual": kkt_worst, "objective_identity_error": objective_worst,
           "calibration_loss_mean": model.calibration_loss})

    recon = bf.evaluate_reconstruction(model.weights, sc["mixed"], sc["reference"])
    # Conventional delay-and-sum weights w0 = a / M also satisfy a^H w0 = 1
    # for unit-modulus steering vectors and serve as the given-weight baseline.
    w0 = bf.ComplexTensor(
        (F, M), [sc["steering"].at(f, m) / M for f in range(F) for m in range(M)])
    baseline = bf.evaluate_reconstruction(w0, sc["mixed"], sc["reference"])
    improvement = baseline.mse / recon.mse
    check("reconstruction_mse", recon.mse > 0,
          {"learned_mse": recon.mse, "delay_sum_mse": baseline.mse,
           "improvement_factor_vs_delay_sum": improvement,
           "mse_per_bin": recon.mse_per_bin})
    check("learned_beats_fixed_weights", recon.mse < 0.9 * baseline.mse,
          {"learned_mse": recon.mse, "delay_sum_mse": baseline.mse})

    # ------------------------------------------------------------------
    # 2. Exact gradients vs central finite differences
    # ------------------------------------------------------------------
    fd = bf.finite_difference_gradient_check(
        model, sc["mixed"], sc["reference"], epsilon=1e-6, max_elements=48, seed=3)
    check("gradients_match_finite_differences",
          fd["grad_mixed_fd_max_abs_error"] < 1e-6
          and fd["grad_calibration_fd_max_abs_error"] < 1e-6, fd)

    grads = bf.spectrum_gradients(model, sc["mixed"], sc["reference"])
    check("gradient_shapes",
          grads.grad_mixed.shape == (F, cfg["mix_frames"], M)
          and grads.grad_calibration.shape == (F, cfg["cal_frames"], M)
          and grads.grad_weights.shape == (F, M),
          {"grad_mixed_shape": grads.grad_mixed.shape,
           "grad_calibration_shape": grads.grad_calibration.shape})

    # ------------------------------------------------------------------
    # 3. Distributed execution under three different frame partitions
    # ------------------------------------------------------------------
    central_grads = grads
    partition_details = {}
    for mode in ("contiguous", "interleaved", "random"):
        partition = bf.partition_endpoints(
            sc["calibration"], sc["mixed"], sc["reference"], K,
            mode=mode, seed=42)
        result = bf.run_distributed(partition.endpoints, sc["steering"], cfg["lam"])
        w_diff = _max_abs_diff(result.model.weights, model.weights)
        gcal_diff = _max_abs_diff(result.grad_calibration,
                                 central_grads.grad_calibration)
        gmix_diff = _max_abs_diff(result.grad_mixed, central_grads.grad_mixed)
        mse_diff = abs(result.mse - central_grads.loss)
        # Local bundles must equal the corresponding centralized frame slices.
        slice_worst = 0.0
        for bundle in result.local_bundles:
            for local_t, global_t in enumerate(bundle.cal_indices):
                for f in range(F):
                    for m in range(M):
                        slice_worst = max(
                            slice_worst,
                            abs(bundle.cal_grad.at(f, local_t, m)
                                - central_grads.grad_calibration.at(f, global_t, m)))
            for local_t, global_t in enumerate(bundle.mix_indices):
                for f in range(F):
                    for m in range(M):
                        slice_worst = max(
                            slice_worst,
                            abs(bundle.mix_grad.at(f, local_t, m)
                                - central_grads.grad_mixed.at(f, global_t, m)))
        ok = max(w_diff, gcal_diff, gmix_diff, mse_diff, slice_worst) < 1e-9
        partition_details[mode] = {
            "passed": ok,
            "weight_max_diff": w_diff,
            "grad_calibration_max_diff": gcal_diff,
            "grad_mixed_max_diff": gmix_diff,
            "mse_abs_diff": mse_diff,
            "local_slice_max_diff": slice_worst,
            "comm_scalar_cells": result.comm.scalar_cells(),
        }
        check(f"partition_invariance_{mode}", ok, partition_details[mode])
    report["partitions"] = partition_details

    # ------------------------------------------------------------------
    # 4. Communication volume independent of frame count (F, M, K fixed)
    # ------------------------------------------------------------------
    comm_scales = []
    cells_seen = set()
    for tc, tm in ((24, 8), (96, 32), (384, 128)):
        scenario = bf.make_scenario(
            bins=F, channels=M, cal_frames=tc, mix_frames=tm,
            lam=cfg["lam"], seed=99)
        partition = bf.partition_endpoints(
            scenario["calibration"], scenario["mixed"], scenario["reference"], K,
            mode="contiguous", seed=7)
        log = bf.CommLog()
        result = bf.run_distributed(partition.endpoints, scenario["steering"],
                                    cfg["lam"], comm=log)
        cells_seen.add(log.scalar_cells())
        comm_scales.append({"T_cal": tc, "T_mix": tm,
                            "scalar_cells": log.scalar_cells(),
                            "wire_bytes_complex128": log.wire_bytes(),
                            "messages": len(log.messages)})
    check("communication_independent_of_frame_count", len(cells_seen) == 1,
          {"scales": comm_scales, "distinct_cell_counts": sorted(cells_seen)})
    report["communication_scaling"] = comm_scales

    # No exchanged payload may carry a frame axis.
    sample_partition = bf.partition_endpoints(
        sc["calibration"], sc["mixed"], sc["reference"], K)
    sample_log = bf.CommLog()
    bf.run_distributed(sample_partition.endpoints, sc["steering"], cfg["lam"],
                       comm=sample_log)
    frame_axis_payloads = [
        {"kind": m.kind, "shape": list(m.shape)} for m in sample_log.messages
        if any(size in (cfg["cal_frames"], cfg["mix_frames"]) for size in m.shape)]
    check("only_fixed_size_statistics_exchanged", not frame_axis_payloads,
          {"payloads": sample_log.report()["payloads"],
           "frame_axis_payloads": frame_axis_payloads})

    # ------------------------------------------------------------------
    # 5. Framing bridge: stridequay windows -> DFT -> distributed training
    # ------------------------------------------------------------------
    import math
    fs, w_len, hop, length = 1000.0, 64, 16, 512
    freq = 125.0
    time_axis = [n / fs for n in range(length)]
    tone = [math.sin(2 * math.pi * freq * tt)
            + 0.3 * math.sin(2 * math.pi * 300 * tt) for tt in time_axis]
    analysis = bf.analyze_array_recording([tone], w_len, hop,
                                         window="hann", sample_rate=fs)
    spec = analysis["spectra"]
    magnitudes = [math.fsum(abs(spec.at(f, t, 0)) for t in range(spec.shape[1]))
                  / spec.shape[1] for f in range(spec.shape[0])]
    peak_bin = max(range(len(magnitudes)), key=lambda f: magnitudes[f])
    check("framing_dft_peak", peak_bin == round(freq * w_len / fs),
          {"peak_bin": peak_bin, "expected_bin": round(freq * w_len / fs),
           "spectra_shape": spec.shape, "frames": analysis["frames"]})

    # Multi-channel time-domain array through the full distributed pipeline.
    delays = [(m - (M - 1) / 2.0) * 0.0004 for m in range(M)]
    rng = __import__("random").Random(42)
    cal_channels, mix_channels = [], []
    for m in range(M):
        ti = int(round(delays[m] * fs))
        cal_channels.append([
            math.sin(2 * math.pi * 200 * (tt - delays[m])) * 0.8
            + rng.gauss(0, 0.5) for tt in time_axis])
        mix_channels.append([
            (math.sin(2 * math.pi * 150 * (time_axis[n - ti]))
             if 0 <= n - ti < length else 0.0)
            + math.sin(2 * math.pi * 200 * (tt - delays[m])) * 0.8
            + rng.gauss(0, 0.5) for n, tt in enumerate(time_axis)])
    cal_an = bf.analyze_array_recording(cal_channels, w_len, hop,
                                         window="hann", sample_rate=fs)
    mix_an = bf.analyze_array_recording(mix_channels, w_len, hop,
                                        window="hann", sample_rate=fs)
    ref_an = bf.analyze_mono_reference(
        [math.sin(2 * math.pi * 150 * tt) for tt in time_axis],
        w_len, hop, window="hann")
    freqs = cal_an["frequencies"]
    a_matrix = bf.steering_from_delays(delays, freqs)
    a_tensor = bf.ComplexTensor(
        (len(freqs), M), [a_matrix[f][m] for f in range(len(freqs))
                          for m in range(M)])
    time_partition = bf.partition_endpoints(
        cal_an["spectra"], mix_an["spectra"], ref_an, K, mode="contiguous")
    time_result = bf.run_distributed(time_partition.endpoints, a_tensor, 0.05)
    time_constraint = time_result.model.constraint_residual()
    check("time_domain_end_to_end",
          time_constraint < 1e-12 and time_result.mse > 0,
          {"constraint_residual": time_constraint,
           "reconstruction_mse": time_result.mse,
           "spectra_shape": cal_an["spectra"].shape})

    report["all_passed"] = not failures
    report["failures"] = failures
    return report


def main() -> int:
    report = run_demo()
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
