"""Fast behavioral tests for the Stride Quay batch coherence subsystem.

Run from the repository root::

    python3 -B -m unittest discover -s tests -v

The heavy evidence suite (all tolerances, diagnosis scenarios and artifacts)
lives in ``verify_coherence.py``; this module keeps a small fast regression
set plus the fast profile of that harness.
"""
from __future__ import annotations

import math
import os
import random
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from stridequay import Layout, Storage, Tensor, tensor  # noqa: E402
from stridequay.coherence import (  # noqa: E402
    Fragment,
    RecordSpec,
    config_from_bins,
    diagnose_against_reference,
    run_sharded_batch,
    run_whole_reference,
)


def hann(n):
    return tuple(0.5 - 0.5 * math.cos(2.0 * math.pi * k / (n - 1)) for k in range(n))


def tiny_experiment(length: int = 128):
    rng = random.Random(7)
    fs, n, hop = 800.0, 32, 8
    weights = hann(n)
    bins = (1, 4, 8)
    targets = (0.9, 0.7, 0.5)
    x0 = [math.sin(2 * math.pi * 4 * t / n) + 0.25 * rng.gauss(0, 1) for t in range(length)]
    x1 = [math.sin(2 * math.pi * 4 * (t - 2) / n) + 0.25 * rng.gauss(0, 1) for t in range(length)]
    spec = RecordSpec("tiny", length, tuple(range(0, length - n + 1, hop)))
    cfg = config_from_bins(fs, n, hop, weights, bins, targets, 0.0)
    return cfg, spec, x0, x1


def fragment_from_segment(fid, end, rid, channel, offset, segment, mode):
    if mode == "contiguous":
        view = tensor((len(segment),), list(segment))
    elif mode == "strided2":
        packed = []
        for value in segment:
            packed.extend((value, -9.0))
        view = Tensor(Storage(packed), Layout((len(segment),), (2,)))
    elif mode == "offset":
        pad = 3
        view = Tensor(
            Storage([7.0] * pad + list(segment) + [7.0]),
            Layout((len(segment),), (1,), offset=pad),
        )
    else:  # reversed-in-storage alias, logical order preserved via layout
        view = Tensor(
            Storage(list(reversed(segment))),
            Layout((len(segment),), (-1,), offset=len(segment) - 1),
        )
    return Fragment(fid, end, rid, channel, offset, view)


class CoherenceBatchTests(unittest.TestCase):
    def test_reference_runs_and_coherence_in_range(self):
        cfg, spec, x0, x1 = tiny_experiment()
        result = run_whole_reference(
            cfg, [spec], {"tiny": (tensor((spec.length,), x0), tensor((spec.length,), x1))}
        )
        self.assertEqual(result.stats["valid_windows"], 13)
        for c in result.coherence:
            self.assertTrue(0.0 <= c <= 1.0 + 1e-12)
        self.assertGreater(result.loss, 0.0)
        # Shared bin-4 tone must yield the highest coherence.
        self.assertAlmostEqual(result.coherence[1], max(result.coherence), places=6)

    def test_sharding_order_and_views_match_reference(self):
        cfg, spec, x0, x1 = tiny_experiment()
        data = {"tiny": (tensor((spec.length,), x0), tensor((spec.length,), x1))}
        ref = run_whole_reference(cfg, [spec], data)

        # Deliberate cuts that cross several window boundaries.
        cuts = [(0, 40), (40, 77), (77, 128)]
        for mode in ("contiguous", "strided2", "offset", "reverse_alias"):
            fragments = []
            for channel, values in ((0, x0), (1, x1)):
                for index, (a, b) in enumerate(cuts):
                    fragments.append(fragment_from_segment(
                        f"f-{mode}-c{channel}-{index}", f"end-{index % 2}",
                        "tiny", channel, a, values[a:b], mode))
            # Arrival order reversed relative to cut order.
            fragments.reverse()
            shard = run_sharded_batch(cfg, [spec], fragments)
            self.assertEqual(shard.window_keys, ref.window_keys, msg=mode)
            self.assertAlmostEqual(shard.loss, ref.loss, delta=1e-8, msg=mode)
            for channel in (0, 1):
                g_ref = ref.gradients["tiny"][channel]
                g_shard = shard.gradients["tiny"][channel]
                worst = max(abs(a - b) for a, b in zip(g_ref, g_shard))
                self.assertLess(worst, 1e-6, msg=f"{mode} ch{channel}")
            # End delivery aligns to original coordinates.
            for frag in fragments:
                delivered = shard.end_gradients[frag.end_id][frag.fragment_id]
                dense = ref.gradients["tiny"][frag.channel]
                expected = [dense[frag.offset + i] for i in range(frag.length)]
                self.assertEqual(delivered, expected, msg=mode)

    def test_unused_positions_have_exact_zero_gradient(self):
        # length 123: last grid origin is 88 -> last window covers 88..119;
        # positions 120..122 are never in any window.
        cfg, spec, x0, x1 = tiny_experiment(length=123)
        result = run_whole_reference(
            cfg, [spec], {"tiny": (tensor((spec.length,), x0), tensor((spec.length,), x1))}
        )
        self.assertEqual(result.stats["valid_windows"], 12)
        for channel in (0, 1):
            grad = result.gradients["tiny"][channel]
            for position in range(120, 123):
                self.assertEqual(grad[position], 0.0)

    def test_no_valid_frequency_gives_zero_loss_and_grad(self):
        from dataclasses import replace
        cfg, spec, x0, x1 = tiny_experiment()
        cfg = replace(cfg, power_floor=1e12)
        result = run_whole_reference(
            cfg, [spec], {"tiny": (tensor((spec.length,), x0), tensor((spec.length,), x1))}
        )
        self.assertEqual(result.loss, 0.0)
        self.assertEqual(result.valid_bins, ())
        for channel in (0, 1):
            self.assertTrue(all(g == 0.0 for g in result.gradients["tiny"][channel]))

    def test_missing_other_channel_windows_excluded(self):
        cfg, spec, x0, _x1 = tiny_experiment()
        # Only channel 0 fragments exist -> every window invalid.
        fragments = [Fragment(
            "only-c0", "end0", "tiny", 0, 0, tensor((spec.length,), x0))]
        result = run_sharded_batch(cfg, [spec], fragments)
        self.assertEqual(result.stats["valid_windows"], 0)
        self.assertEqual(result.loss, 0.0)
        self.assertTrue(all(
            g == 0.0 for ch in (0, 1) for g in result.gradients["tiny"][ch]))

    def test_diagnosis_detects_gradient_attribution_bug(self):
        from dataclasses import replace
        cfg, spec, x0, x1 = tiny_experiment()
        ref = run_whole_reference(
            cfg, [spec], {"tiny": (tensor((spec.length,), x0), tensor((spec.length,), x1))})
        # Correct forward result, but fragment-local gradients are assembled at
        # local indices instead of original positions (offset forgotten).
        shifted = []
        for channel, values in ((0, x0), (1, x1)):
            shifted.append(fragment_from_segment(
                f"s-c{channel}", "end0", "tiny", channel, 8, values[8:], "contiguous"))
        bug_map = {"tiny": ([0.0] * spec.length, [0.0] * spec.length)}
        for frag in shifted:
            true_grad = ref.gradients["tiny"][frag.channel]
            target = bug_map["tiny"][frag.channel]
            for i in range(frag.length):
                target[i] += true_grad[frag.offset + i]  # correct slice, wrong destination
        bug_result = replace(ref, gradients=bug_map, end_gradients={})
        report = diagnose_against_reference(ref, bug_result)
        self.assertEqual(report.first_failing_stage, "gradient_attribution")
        self.assertGreater(report.gradient_diff.lost_nonzero, 0)


class FastHarnessProfileTests(unittest.TestCase):
    def test_verify_fast_profile_all_green(self):
        import verify_coherence
        report = verify_coherence.run_checks("fast")
        self.assertTrue(report["ok"], msg=[c for c in report["checks"] if not c["ok"]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
