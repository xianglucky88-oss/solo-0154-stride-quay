"""Verification suite for stridequay.beamforming.

Run from /workspace with either::

    python3 -B -m unittest tests.test_beamforming -v
    python3 -B tests/test_beamforming.py

The suite checks the closed-form constrained solution, hand-computed
metrics, analytic gradients against central finite differences,
centralized/distributed equivalence under several frame partitions,
frame-count-independent communication, and the stridequay framing bridge.
"""
from __future__ import annotations

import math
import os
import random
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import beam_example  # noqa: E402
from stridequay import beamforming as bf  # noqa: E402


class HandComputedSolutionTest(unittest.TestCase):
    def test_diagonal_covariance_closed_form(self):
        # F=1, M=2, N=2 calibration frames e1=(1,0), e2=(0,1):
        # S = I, lambda = 1 -> A = S/N + lambda I = 1.5 I.
        # a = (1,1): Q = (2/3)I, d = a^H Q a = 4/3, w = q/d = (1/2, 1/2).
        calibration = bf.ComplexTensor((1, 2, 2), [1 + 0j, 0j, 0j, 1 + 0j])
        steering = bf.ComplexTensor((1, 2), [1 + 0j, 1 + 0j])
        model = bf.learn_weights(calibration, steering, 1.0)
        w = model.weights
        self.assertAlmostEqual(w.at(0, 0).real, 0.5, places=12)
        self.assertAlmostEqual(w.at(0, 1).real, 0.5, places=12)
        self.assertAlmostEqual(w.at(0, 0).imag, 0.0, places=12)
        self.assertAlmostEqual(model.constraint_residual(), 0.0, places=14)
        self.assertAlmostEqual(model.fits[0].denom, 4.0 / 3.0, places=12)
        self.assertAlmostEqual(model.calibration_loss_per_bin[0], 0.75, places=12)

    def test_shared_steering_vector_broadcast(self):
        calibration = bf.make_scenario(bins=3, channels=2, cal_frames=4,
                                      mix_frames=2, seed=1)["calibration"]
        shared_a = [1.0 + 0j, 0.5j]
        model = bf.learn_weights(calibration, shared_a, 0.5)
        self.assertEqual(model.weights.shape, (3, 2))
        for f in range(3):
            self.assertLess(model.fits[f].constraint_residual(), 1e-13)

    def test_invalid_regularization_rejected(self):
        sc = bf.make_scenario(bins=1, channels=2, cal_frames=3, mix_frames=1)
        with self.assertRaises(ValueError):
            bf.learn_weights(sc["calibration"], sc["steering"], 0.0)
        with self.assertRaises(ValueError):
            bf.learn_weights(sc["calibration"], sc["steering"], -0.1)


class OptimalityAndConstraintTest(unittest.TestCase):
    def test_random_cases_satisfy_kkt_and_value_identity(self):
        cases = [(1, 2, 5, 0.2, 1), (2, 3, 12, 0.7, 2),
                 (3, 4, 20, 0.05, 3), (2, 5, 30, 2.0, 4)]
        for f_count, m_count, t_cal, lam, seed in cases:
            with self.subTest(seed=seed):
                sc = bf.make_scenario(bins=f_count, channels=m_count,
                                      cal_frames=t_cal, mix_frames=4,
                                      lam=lam, seed=seed)
                model = bf.learn_weights(sc["calibration"], sc["steering"], lam)
                self.assertLess(model.constraint_residual(), 1e-12)
                for fit in model.fits:
                    aw = bf.cmat_vec(fit.A, fit.w)
                    mu = 1.0 / fit.denom
                    for m in range(m_count):
                        self.assertAlmostEqual(aw[m], mu * fit.a[m], places=10)
                    direct = bf.cdot_ah(fit.w, bf.cmat_vec(fit.A, fit.w)).real
                    self.assertAlmostEqual(direct, fit.objective, places=10)
                    # The objective must be the constrained minimum: perturb
                    # along a feasible direction a^H delta = 0 and check the
                    # quadratic grows for both signs.
                    delta = [1.0 + 0j] + [0j] * (m_count - 1)
                    # project delta onto the null space of a^H
                    ah_delta = bf.cdot_ah(fit.a, delta)
                    a_norm2 = bf.cdot_ah(fit.a, fit.a).real
                    delta = [delta[m] - fit.a[m] * (ah_delta / a_norm2)
                             for m in range(m_count)]
                    self.assertAlmostEqual(bf.cdot_ah(fit.a, delta), 0j, places=12)
                    j0 = fit.objective
                    for eps in (1e-3, -1e-3):
                        w_pert = [fit.w[m] + eps * delta[m] for m in range(m_count)]
                        jp = bf.cdot_ah(w_pert, bf.cmat_vec(fit.A, w_pert)).real
                        self.assertGreaterEqual(jp + 1e-12, j0)


class ReconstructionMetricTest(unittest.TestCase):
    def test_manual_mean_squared_error(self):
        w = bf.ComplexTensor((1, 2), [0.5 + 0j, 0.5 + 0j])
        # frame t0 = (1,0) -> y0 = 0.5 ; frame t1 = (0,1) -> y1 = 0.5
        mixed = bf.ComplexTensor((1, 2, 2), [1 + 0j, 0j, 0j, 1 + 0j])
        reference = bf.ComplexTensor((1, 2), [0.5 + 0j, 0.25 + 0j])
        result = bf.evaluate_reconstruction(w, mixed, reference)
        self.assertAlmostEqual(result.outputs.at(0, 0), 0.5 + 0j, places=12)
        self.assertAlmostEqual(result.outputs.at(0, 1), 0.5 + 0j, places=12)
        # errors (0, 0.25): global mean |e|^2 = (0 + 1/16) / 2 = 1/32;
        # mse_per_bin is the per-bin mean over its two frames, also 1/32.
        self.assertAlmostEqual(result.mse, 1.0 / 32.0, places=12)
        self.assertAlmostEqual(result.mse_per_bin[0], 1.0 / 32.0, places=12)

    def test_learned_weights_beat_delay_sum_on_scenario(self):
        sc = bf.make_scenario(bins=6, channels=4, cal_frames=48, mix_frames=16,
                              lam=0.35, seed=2026)
        model = bf.learn_weights(sc["calibration"], sc["steering"], 0.35)
        learned = bf.evaluate_reconstruction(
            model.weights, sc["mixed"], sc["reference"]).mse
        f_count, m_count = sc["steering"].shape
        w0 = bf.ComplexTensor(
            (f_count, m_count),
            [sc["steering"].at(f, m) / m_count
             for f in range(f_count) for m in range(m_count)])
        baseline = bf.evaluate_reconstruction(w0, sc["mixed"], sc["reference"]).mse
        self.assertLess(learned, 0.8 * baseline)


class GradientFiniteDifferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sc = bf.make_scenario(bins=2, channels=2, cal_frames=5,
                                  mix_frames=3, lam=0.3, seed=5)
        cls.model = bf.learn_weights(cls.sc["calibration"], cls.sc["steering"], 0.3)
        cls.grads = bf.spectrum_gradients(cls.model, cls.sc["mixed"],
                                          cls.sc["reference"])

    def test_gradient_shapes_and_finite_differences(self):
        self.assertEqual(self.grads.grad_mixed.shape, (2, 3, 2))
        self.assertEqual(self.grads.grad_calibration.shape, (2, 5, 2))
        self.assertEqual(self.grads.grad_weights.shape, (2, 2))
        report = bf.finite_difference_gradient_check(
            self.model, self.sc["mixed"], self.sc["reference"],
            epsilon=1e-6, max_elements=20, seed=1)
        self.assertLess(report["grad_mixed_fd_max_abs_error"], 2e-6)
        self.assertLess(report["grad_calibration_fd_max_abs_error"], 2e-6)

    def test_calibration_objective_gradient_finite_difference(self):
        cal = self.sc["calibration"]
        grad = self.grads.grad_calibration_objective
        rng = random.Random(0)
        indices = list(range(len(cal.data)))
        rng.shuffle(indices)
        indices = indices[:16]
        h = 1e-6
        worst = 0.0

        def calibration_loss(ct):
            return bf.learn_weights(ct, self.sc["steering"], 0.3).calibration_loss

        for idx in indices:
            for part in ("real", "imag"):
                base = cal.data[idx]
                up, down = list(cal.data), list(cal.data)
                if part == "real":
                    up[idx], down[idx] = base + h, base - h
                else:
                    up[idx], down[idx] = base + 1j * h, base - 1j * h
                lp = calibration_loss(bf.ComplexTensor(cal.shape, up))
                lm = calibration_loss(bf.ComplexTensor(cal.shape, down))
                fd = (lp - lm) / (2 * h)
                analytic = grad.data[idx].real if part == "real" else grad.data[idx].imag
                worst = max(worst, abs(fd - analytic))
        self.assertLess(worst, 2e-6)

    def test_m1_constraint_makes_calibration_gradient_zero(self):
        # With one channel the unit-response constraint alone fixes w for every
        # calibration frame set, so the reconstruction gradient wrt cal spectra
        # through the solver must vanish (a strong algebraic invariant).
        sc = bf.make_scenario(bins=2, channels=1, cal_frames=6,
                              mix_frames=4, lam=0.5, seed=9)
        model = bf.learn_weights(sc["calibration"], sc["steering"], 0.5)
        grads = bf.spectrum_gradients(model, sc["mixed"], sc["reference"])
        self.assertLess(max(abs(v) for v in grads.grad_calibration.data), 1e-12)


class DistributedEquivalenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sc = bf.make_scenario(bins=4, channels=3, cal_frames=24,
                                  mix_frames=10, lam=0.5, seed=11)
        cls.central = bf.learn_weights(cls.sc["calibration"],
                                       cls.sc["steering"], 0.5)
        cls.central_grads = bf.spectrum_gradients(
            cls.central, cls.sc["mixed"], cls.sc["reference"])

    def _assert_close_tensor(self, actual, expected, tol=1e-9):
        self.assertEqual(actual.shape, expected.shape)
        worst = max(abs(a - b) for a, b in zip(actual.data, expected.data))
        self.assertLess(worst, tol)

    def test_three_partitions_match_centralized(self):
        for mode in ("contiguous", "interleaved", "random"):
            with self.subTest(mode=mode):
                partition = bf.partition_endpoints(
                    self.sc["calibration"], self.sc["mixed"], self.sc["reference"],
                    3, mode=mode, seed=42)
                result = bf.run_distributed(partition.endpoints,
                                            self.sc["steering"], 0.5)
                self._assert_close_tensor(result.model.weights,
                                          self.central.weights)
                self._assert_close_tensor(result.grad_calibration,
                                          self.central_grads.grad_calibration)
                self._assert_close_tensor(result.grad_mixed,
                                          self.central_grads.grad_mixed)
                self.assertAlmostEqual(result.mse, self.central_grads.loss,
                                       places=9)

    def test_local_gradients_are_exact_frame_slices(self):
        partition = bf.partition_endpoints(
            self.sc["calibration"], self.sc["mixed"], self.sc["reference"],
            3, mode="interleaved", seed=42)
        result = bf.run_distributed(partition.endpoints,
                                    self.sc["steering"], 0.5)
        for bundle in result.local_bundles:
            for local_t, global_t in enumerate(bundle.cal_indices):
                for f in range(4):
                    for m in range(3):
                        self.assertAlmostEqual(
                            bundle.cal_grad.at(f, local_t, m),
                            self.central_grads.grad_calibration.at(f, global_t, m),
                            places=12)
            for local_t, global_t in enumerate(bundle.mix_indices):
                for f in range(4):
                    for m in range(3):
                        self.assertAlmostEqual(
                            bundle.mix_grad.at(f, local_t, m),
                            self.central_grads.grad_mixed.at(f, global_t, m),
                            places=12)

    def test_single_worker_matches_centralized(self):
        partition = bf.partition_endpoints(
            self.sc["calibration"], self.sc["mixed"], self.sc["reference"], 1)
        result = bf.run_distributed(partition.endpoints,
                                    self.sc["steering"], 0.5)
        self._assert_close_tensor(result.model.weights, self.central.weights,
                                  tol=1e-12)
        self._assert_close_tensor(result.grad_calibration,
                                  self.central_grads.grad_calibration, tol=1e-12)

    def test_cal_only_and_mix_only_endpoints(self):
        # Full calibration across two ends; mixed frames live only at end 0.
        partition = bf.partition_endpoints(
            self.sc["calibration"], self.sc["mixed"], self.sc["reference"],
            2, mode="contiguous", seed=3)
        ep0, ep1 = partition.endpoints
        cal_only_ep1 = bf.Endpoint(
            1, calibration=ep1.calibration, cal_indices=ep1.cal_indices)
        result = bf.run_distributed([ep0, cal_only_ep1],
                                    self.sc["steering"], 0.5)
        # Reference centralized gradients on the same mixed group (group 0).
        mix_g0 = bf._slice_frames(self.sc["mixed"], partition.mix_groups[0])
        ref_g0 = bf._slice_frames_2d(self.sc["reference"], partition.mix_groups[0])
        recon = bf.evaluate_reconstruction(self.central.weights, mix_g0, ref_g0)
        self.assertAlmostEqual(result.mse, recon.mse, places=12)
        ref_grads = bf.spectrum_gradients(self.central, mix_g0, ref_g0)
        self._assert_close_tensor(result.grad_mixed, ref_grads.grad_mixed, tol=1e-12)
        # Calibration gradient is propagated from the same retained mix group
        # through the fully aggregated calibration model.
        self._assert_close_tensor(result.grad_calibration,
                                  ref_grads.grad_calibration, tol=1e-9)

    def test_communication_volume_invariant_to_frame_count(self):
        cells = {}
        reports = {}
        for tc, tm in ((12, 6), (48, 24), (120, 60)):
            sc = bf.make_scenario(bins=5, channels=4, cal_frames=tc,
                                  mix_frames=tm, lam=0.4, seed=5)
            partition = bf.partition_endpoints(
                sc["calibration"], sc["mixed"], sc["reference"], 4)
            log = bf.CommLog()
            result = bf.run_distributed(partition.endpoints, sc["steering"],
                                         0.4, comm=log)
            cells[(tc, tm)] = log.scalar_cells()
            reports[(tc, tm)] = log.report()
        self.assertEqual(len(set(cells.values())), 1, cells)
        # Expected fixed formula for F=5, M=4, K=4 (complex counted as 2 cells).
        # per endpoint: cal S 2*F*M^2 + 1 count; weights 2*F*M + 1;
        # mixed gw 2*F*M + F+1 energy; h 2*F*M + 1 count.
        per_endpoint = (2 * 5 * 16 + 1) + (2 * 5 * 4 + 1) \
            + (2 * 5 * 4 + (5 + 1)) + (2 * 5 * 4 + 1)
        self.assertEqual(cells[(12, 6)], 4 * per_endpoint)
        # Every payload shape is built only from F, M, K-related dimensions.
        for message in reports[(120, 60)]["payloads"]:
            for dim in message["shape"]:
                self.assertIn(dim, (1, 5, 4))  # 1 scalar, F=5, M=4

    def test_comm_log_counts_complex_as_two_scalars(self):
        log = bf.CommLog()
        log.record("p", "upstream", 0, "stat", (2, 3))
        log.record("p", "broadcast", 0, "scalar", (1,), complex_cells=0,
                   real_cells=2)
        self.assertEqual(log.scalar_cells(), 2 * 6 + 2)
        self.assertEqual(log.wire_bytes(), 16 * 6 + 8 * 2)


class FramingBridgeTest(unittest.TestCase):
    def test_stridequay_window_framing_and_dft_peak(self):
        fs, width, hop, length = 1000.0, 64, 16, 512
        freq = 125.0
        signal = [math.sin(2 * math.pi * freq * n / fs)
                  + 0.3 * math.sin(2 * math.pi * 300 * n / fs)
                  for n in range(length)]
        analysis = bf.analyze_array_recording([signal], width, hop,
                                             window="hann", sample_rate=fs)
        spectra = analysis["spectra"]
        self.assertEqual(spectra.shape[2], 1)
        self.assertGreater(analysis["frames"], 0)
        magnitudes = [
            math.fsum(abs(spectra.at(f, t, 0)) for t in range(spectra.shape[1]))
            / spectra.shape[1] for f in range(spectra.shape[0])]
        peak = max(range(len(magnitudes)), key=lambda f: magnitudes[f])
        self.assertEqual(peak, round(freq * width / fs))
        reference = bf.analyze_mono_reference(signal, width, hop, window="hann")
        self.assertEqual(reference.shape, (spectra.shape[0], spectra.shape[1]))
        worst = max(abs(reference.at(f, t) - spectra.at(f, t, 0))
                    for f in range(spectra.shape[0])
                    for t in range(spectra.shape[1]))
        self.assertLess(worst, 1e-12)

    def test_time_domain_pipeline_runs_distributed(self):
        rng = random.Random(0)
        m_count, width, hop, length = 2, 32, 8, 256
        fs = 8000.0
        axis = [n / fs for n in range(length)]
        delays = [0.0, 0.0003]
        cal = [[math.sin(2 * math.pi * 500 * (tt - delays[m]))
                + rng.gauss(0, 0.3) for tt in axis] for m in range(m_count)]
        target = [math.sin(2 * math.pi * 300 * tt) for tt in axis]
        mix = []
        for m in range(m_count):
            shift = int(round(delays[m] * fs))
            mix.append([
                (target[n - shift] if 0 <= n - shift < length else 0.0)
                + math.sin(2 * math.pi * 500 * (tt - delays[m]))
                + rng.gauss(0, 0.3) for n, tt in enumerate(axis)])
        cal_an = bf.analyze_array_recording(cal, width, hop, sample_rate=fs)
        mix_an = bf.analyze_array_recording(mix, width, hop, sample_rate=fs)
        ref_an = bf.analyze_mono_reference(target, width, hop)
        a_matrix = bf.steering_from_delays(delays, cal_an["frequencies"])
        f_count = cal_an["spectra"].shape[0]
        a_tensor = bf.ComplexTensor(
            (f_count, m_count),
            [a_matrix[f][m] for f in range(f_count) for m in range(m_count)])
        partition = bf.partition_endpoints(
            cal_an["spectra"], mix_an["spectra"], ref_an, 2)
        result = bf.run_distributed(partition.endpoints, a_tensor, 0.1)
        self.assertLess(result.model.constraint_residual(), 1e-12)
        self.assertGreater(result.mse, 0.0)
        self.assertIsNotNone(result.grad_calibration)
        self.assertIsNotNone(result.grad_mixed)

    def test_existing_stridequay_float_api_still_available(self):
        from stridequay import linear, permute, tensor
        data = tensor((2, 1, 2), [1, 2, 3, 4])
        weights = permute(tensor((2, 2), [1, 0, 2, 3]), (1, 0))
        result = linear(data, weights, tensor((2,), [-1, 1]))
        # Same expectation as example.py's batched_linear workflow.
        self.assertEqual(result.values(), (0, 9, 2, 19))


class DemoReportTest(unittest.TestCase):
    def test_beam_example_report_all_passed(self):
        report = beam_example.run_demo()
        self.assertTrue(report["all_passed"], msg=report.get("failures"))
        for name, check in report["checks"].items():
            self.assertTrue(check["passed"], msg=f"{name}: {check['detail']}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
