#!/usr/bin/env python3
"""Acceptance verification for Stride Quay batch coherence training.

This script is the executable evidence for the delivery contract:

* an independent brute-force Welch reference (plain lists + cmath);
* sharded-vs-whole loss/gradient invariance under changed cuts, arrival order
  and Stride Quay readable tensor views (tolerances 1e-8 / 1e-6);
* central-difference gradient checks for every sample of a small case and for
  all three batch weighting modes;
* exact-zero gradients for samples outside participating windows, and the
  loss=gradient=0 rule when no target frequency / window is valid;
* a missing-sample + cross-seam scenario with read-audit and delivery checks;
* staged diagnosis of three plausible broken baselines (window inclusion,
  frequency convention, gradient attribution) with measured first divergence.

Run:  python3 -B verify_coherence.py            # full evidence + artifacts
      python3 -B verify_coherence.py --fast     # small smoke profile
"""
from __future__ import annotations

import argparse
import cmath
import json
import math
import os
import random
import sys
from dataclasses import replace
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from stridequay import Layout, Storage, Tensor, select, tensor, windows as sq_windows  # noqa: E402
from stridequay.coherence import (  # noqa: E402
    STAGE_FREQUENCY,
    STAGE_GRADIENTS,
    STAGE_MATCHED,
    STAGE_WINDOWS,
    Fragment,
    FragmentSource,
    ReadAuditor,
    RecordSpec,
    assert_invariance,
    config_from_bins,
    diagnose_against_reference,
    run_coherence_batch,
    run_sharded_batch,
    run_whole_reference,
)

SEED = 20261210
FS = 1000.0
N = 64
HOP = 16
TARGET_BINS = (4, 8, 12, 16, 24, 32)
TARGET_COH = (0.92, 0.78, 0.55, 0.88, 0.35, 0.66)
RECORD_LENGTHS = (256, 300, 200)
LOSS_TOL = 1e-8
GRAD_TOL = 1e-6

ARTIFACT_DIR = os.path.join(HERE, "artifacts")


# --------------------------------------------------------------------------- #
# Experiment construction (deterministic two-channel records)
# --------------------------------------------------------------------------- #
def hann_weights(n: int) -> tuple[float, ...]:
    return tuple(0.5 - 0.5 * math.cos(2.0 * math.pi * k / (n - 1)) for k in range(n))


def gen_signals(seed: int, record_index: int, length: int, n_win: int):
    """Two pickup channels sharing clock; shared tones + independent noise."""
    rng = random.Random(seed + 1009 * (record_index + 1))
    x0 = [0.35] * length  # shared DC component (DC must be retained)
    x1 = [0.35] * length
    shared_phase = rng.uniform(0.0, 2.0 * math.pi)
    # Fixed sensor geometry: the same integer-sample delay applies to every
    # record, so the inter-channel cross-phase at shared bins is consistent
    # across the batch and pooled Welch coherence stays physically meaningful.
    delay = 2
    for bin_index, amplitude in ((8, 1.0), (16, 0.75)):
        phase1 = shared_phase + 2.0 * math.pi * bin_index * delay / n_win
        for t in range(length):
            x0[t] += amplitude * math.sin(2.0 * math.pi * bin_index * t / n_win + shared_phase)
            x1[t] += amplitude * math.sin(2.0 * math.pi * bin_index * t / n_win + phase1)
    channel_tones = {0: ((12, 0.50), (24, 0.40)), 1: ((12, 0.45), (32, 0.40))}
    for channel in (0, 1):
        arr = x0 if channel == 0 else x1
        for bin_index, amplitude in channel_tones[channel]:
            phase = rng.uniform(0.0, 2.0 * math.pi)
            for t in range(length):
                arr[t] += amplitude * math.sin(
                    2.0 * math.pi * bin_index * t / n_win + phase
                )
    for t in range(length):
        x0[t] += 0.30 * rng.gauss(0.0, 1.0)
        x1[t] += 0.30 * rng.gauss(0.0, 1.0)
    return x0, x1


def build_experiment(*, fast: bool = False):
    if fast:
        lengths = (128, 96)
        bins = (1, 4, 8)
        targets = (0.9, 0.7, 0.5)
        n_win, hop, fs = 32, 8, 800.0
    else:
        lengths = RECORD_LENGTHS
        bins = TARGET_BINS
        targets = TARGET_COH
        n_win, hop, fs = N, HOP, FS
    weights = hann_weights(n_win)
    specs = [
        RecordSpec(f"rec{r + 1:02d}", length, tuple(range(0, length - n_win + 1, hop)))
        for r, length in enumerate(lengths)
    ]
    data: dict[str, tuple[list[float], list[float]]] = {}
    tensor_data: dict[str, tuple[object, object]] = {}
    for r, length in enumerate(lengths):
        x0, x1 = gen_signals(SEED if not fast else SEED + 1, r, length, n_win)
        rid = specs[r].record_id
        data[rid] = (x0, x1)
        tensor_data[rid] = (tensor((length,), x0), tensor((length,), x1))

    cfg_floor0 = config_from_bins(
        fs, n_win, hop, weights, bins, targets, 0.0
    )
    ref_floor0 = run_whole_reference(cfg_floor0, specs, tensor_data)
    weakest = sorted(
        min(ref_floor0.psd_channel0[j], ref_floor0.psd_channel1[j])
        for j in range(len(bins))
    )
    # Choose the batch floor between the 2nd and 3rd weakest target so the
    # fixture exercises mixed gating (both channels must clear it).
    floor = (weakest[1] + weakest[2]) / 2.0 if len(weakest) >= 3 else weakest[0] * 0.5
    cfg = config_from_bins(fs, n_win, hop, weights, bins, targets, floor)
    ref = run_whole_reference(cfg, specs, tensor_data)
    return {
        "fast": fast,
        "fs": fs, "n_win": n_win, "hop": hop, "bins": bins, "targets": targets,
        "weights": weights, "lengths": lengths, "floor": floor,
        "specs": specs, "data": data, "tensor_data": tensor_data,
        "cfg": cfg, "ref": ref, "ref_floor0": ref_floor0, "weakest_psd": weakest,
    }


# --------------------------------------------------------------------------- #
# Fragment / view construction at simulated endpoints
# --------------------------------------------------------------------------- #
def random_intervals(total: int, rng: random.Random, lo: int = 34, hi: int = 78):
    intervals = []
    pos = 0
    while pos < total:
        remaining = total - pos
        if remaining <= hi:
            seg_len = remaining
        else:
            seg_len = rng.randint(lo, min(hi, remaining - lo))
            if seg_len < 1:
                seg_len = remaining
        intervals.append((pos, pos + seg_len))
        pos += seg_len
    return intervals


def make_logical_view(segment: list[float], mode: str):
    length = len(segment)
    if mode == "contiguous":
        return tensor((length,), list(segment))
    if mode == "select_parent":
        pad_l, pad_r = 2, 3
        packed = [-1.0] * pad_l + list(segment) + [-2.0] * pad_r
        parent = tensor((len(packed),), packed)
        return select(parent, slice(pad_l, pad_l + length))
    if mode == "offset_storage":
        pad = 5
        storage = Storage([9.0] * pad + list(segment) + [9.0] * 4)
        return Tensor(storage, Layout((length,), (1,), offset=pad))
    if mode == "strided2":
        packed: list[float] = []
        for value in segment:
            packed.append(value)
            packed.append(-3.0)
        storage = Storage(packed)
        return Tensor(storage, Layout((length,), (2,)))
    raise ValueError(f"unknown view mode {mode}")


def build_fragments(bundle, *, plan: str = "random", view_modes=("contiguous",),
                    seed: int = 1, shuffle_arrival: bool = False,
                    end_count: int = 3, id_prefix: str = "f"):
    rng = random.Random(seed)
    fragments: list[Fragment] = []
    mode_cycle = tuple(view_modes)
    counter = 0
    for spec in bundle["specs"]:
        rid = spec.record_id
        length = spec.length
        for channel in (0, 1):
            values = bundle["data"][rid][channel]
            if plan == "random":
                intervals = random_intervals(length, rng)
            elif plan == "fixed37":
                intervals = [(a, min(a + 37, length)) for a in range(0, length, 37)]
            elif plan == "single":
                intervals = [(0, length)]
            else:
                raise ValueError(plan)
            for start, end in intervals:
                segment = values[start:end]
                mode = mode_cycle[counter % len(mode_cycle)]
                view = make_logical_view(segment, mode)
                fragments.append(Fragment(
                    fragment_id=f"{id_prefix}-{rid}-c{channel}-{start:03d}-{end:03d}",
                    end_id=f"end-{counter % end_count}",
                    record_id=rid, channel=channel, offset=start, view=view,
                ))
                counter += 1
    if shuffle_arrival:
        rng.shuffle(fragments)
    return fragments


def snapshot_fragments(fragments):
    return {f.fragment_id: tuple(f.view.values()) for f in fragments}


def fragments_unchanged(fragments, before):
    return all(tuple(f.view.values()) == before[f.fragment_id] for f in fragments)


# --------------------------------------------------------------------------- #
# Independent brute-force Welch reference (different code path)
# --------------------------------------------------------------------------- #
def independent_reference(bundle, floor: float) -> dict:
    fs, n, hop = bundle["fs"], bundle["n_win"], bundle["hop"]
    weights = bundle["weights"]
    bins = bundle["bins"]
    targets = bundle["targets"]
    specs = bundle["specs"]
    data = bundle["data"]
    j_count = len(bins)
    w2 = math.fsum(w * w for w in weights)
    tasks = [(spec.record_id, origin) for spec in specs for origin in spec.origins]
    total_windows = len(tasks)
    psd0 = [0.0] * j_count
    psd1 = [0.0] * j_count
    cross = [0j] * j_count
    for rid, origin in tasks:
        x0, x1 = data[rid]
        z0 = [weights[k] * x0[origin + k] for k in range(n)]
        z1 = [weights[k] * x1[origin + k] for k in range(n)]
        for j, bin_index in enumerate(bins):
            factor = 1.0 if bin_index == 0 or (n % 2 == 0 and bin_index == n // 2) else 2.0
            x_dft0 = sum(
                z0[k] * cmath.exp(-2.0j * math.pi * bin_index * k / n) for k in range(n)
            )
            x_dft1 = sum(
                z1[k] * cmath.exp(-2.0j * math.pi * bin_index * k / n) for k in range(n)
            )
            scale = factor / (fs * w2 * total_windows)
            psd0[j] += scale * (x_dft0.real ** 2 + x_dft0.imag ** 2)
            psd1[j] += scale * (x_dft1.real ** 2 + x_dft1.imag ** 2)
            cross[j] += scale * (x_dft0 * x_dft1.conjugate())
    coherence = []
    mask = []
    for j in range(j_count):
        denom = psd0[j] * psd1[j]
        c_value = (cross[j].real ** 2 + cross[j].imag ** 2) / denom if denom > 0 else 0.0
        coherence.append(c_value)
        mask.append(psd0[j] > floor and psd1[j] > floor)
    valid = [j for j, flag in enumerate(mask) if flag]
    loss = math.fsum((coherence[j] - targets[j]) ** 2 for j in valid) / len(valid) if valid else 0.0
    return {
        "loss": loss, "coherence": coherence, "mask": mask,
        "valid_bins": [bins[j] for j in valid], "psd0": psd0, "psd1": psd1,
        "window_keys": tasks,
    }


# --------------------------------------------------------------------------- #
# Finite-difference gradient check on a small exhaustive case
# --------------------------------------------------------------------------- #
def gradcheck_exhaustive() -> dict:
    rng = random.Random(99)
    fs, n, hop, length = 800.0, 32, 8, 96
    weights = hann_weights(n)
    bins = (1, 2, 4, 8)
    targets = (0.9, 0.7, 0.5, 0.8)
    x0 = [math.sin(2 * math.pi * 4 * t / n) + 0.3 * rng.gauss(0, 1) for t in range(length)]
    x1 = [math.sin(2 * math.pi * 4 * (t - 2) / n) + 0.3 * rng.gauss(0, 1) for t in range(length)]
    spec = RecordSpec("tiny", length, tuple(range(0, length - n + 1, hop)))
    cfg = config_from_bins(fs, n, hop, weights, bins, targets, 0.0)

    def loss_with(d0, d1, mode=cfg.weighting, detrend=False):
        c = replace(cfg, weighting=mode, detrend_mean=detrend)
        return run_whole_reference(
            c, [spec], {"tiny": (tensor((length,), d0), tensor((length,), d1))},
            compute_gradients=False,
        ).loss

    reference = run_whole_reference(cfg, [spec],
                                    {"tiny": (tensor((length,), x0), tensor((length,), x1))})
    eps = 1e-5
    worst = 0.0
    checked = 0
    for channel, data, grad in ((0, x0, reference.gradients["tiny"][0]),
                                (1, x1, reference.gradients["tiny"][1])):
        for p in range(length):
            plus = list(data); plus[p] += eps
            minus = list(data); minus[p] -= eps
            if channel == 0:
                lp = loss_with(plus, x1)
                lm = loss_with(minus, x1)
            else:
                lp = loss_with(x0, plus)
                lm = loss_with(x0, minus)
            fd = (lp - lm) / (2 * eps)
            worst = max(worst, abs(fd - grad[p]))
            checked += 1
    # Alternative modes + the detrend injection on a sample of coordinates.
    alt_worst = 0.0
    for mode in ("record_equal", "per_record_mse"):
        res = run_whole_reference(
            replace(cfg, weighting=mode), [spec],
            {"tiny": (tensor((length,), x0), tensor((length,), x1))})
        for channel, data in ((0, x0), (1, x1)):
            grad = res.gradients["tiny"][channel]
            for p in (0, 7, 31, 40, 55, 64, 88, 95):
                plus = list(data); plus[p] += eps
                minus = list(data); minus[p] -= eps
                if channel == 0:
                    lp = loss_with(plus, x1, mode=mode)
                    lm = loss_with(minus, x1, mode=mode)
                else:
                    lp = loss_with(x0, plus, mode=mode)
                    lm = loss_with(x0, minus, mode=mode)
                fd = (lp - lm) / (2 * eps)
                alt_worst = max(alt_worst, abs(fd - grad[p]))
    return {"checked_coordinates": checked, "max_abs_error_default": worst,
            "max_abs_error_alt_modes": alt_worst, "eps": eps}


# --------------------------------------------------------------------------- #
# Gap / missing-sample scenario
# --------------------------------------------------------------------------- #
class CoverageSource:
    """Whole-record source with authoritative missing intervals (validation)."""

    def __init__(self, specs, data, missing):
        self._specs = {s.record_id: s for s in specs}
        self._data = data
        self._missing = missing

    def record_length(self, record_id):
        return self._specs[record_id].length

    def has(self, record_id, channel, position):
        spec = self._specs[record_id]
        if not 0 <= position < spec.length:
            return False
        for a, b in self._missing.get((record_id, channel), ()):
            if a <= position < b:
                return False
        return True

    def read(self, record_id, channel, position):
        return float(self._data[record_id][channel][position])


def build_gap_fragments(bundle):
    """Fragment layout with a hole in rec01 channel1 [100,140); seam at 150."""
    rng = random.Random(4242)
    fragments = []
    counter = 0

    def add_interval(rid, channel, start, end, *, split_seam=None):
        nonlocal counter
        bounds = [start]
        if split_seam is not None and start < split_seam < end:
            bounds.append(split_seam)
        pos = start
        while pos < end:
            remaining = end - pos
            if remaining <= 60:
                nxt = end
            else:
                step = rng.randint(28, 60)
                nxt = min(end, pos + step)
            bounds.append(nxt)
            pos = nxt
        for a, b in zip(bounds, bounds[1:]):
            if b <= a:
                continue
            seg = bundle["data"][rid][channel][a:b]
            mode = ("contiguous", "offset_storage", "strided2")[counter % 3]
            view = make_logical_view(seg, mode)
            fragments.append(Fragment(
                f"gap-{rid}-c{channel}-{a:03d}-{b:03d}", f"end-gap-{counter % 2}",
                rid, channel, a, view))
            counter += 1

    for spec in bundle["specs"]:
        rid = spec.record_id
        length = spec.length
        if rid == "rec01":
            add_interval(rid, 0, 0, length)
            add_interval(rid, 1, 0, 100)
            add_interval(rid, 1, 140, length, split_seam=150)
        else:
            add_interval(rid, 0, 0, length)
            add_interval(rid, 1, 0, length)
    return fragments


# --------------------------------------------------------------------------- #
# Buggy baselines for the staged diagnosis
# --------------------------------------------------------------------------- #
def build_bug_a_window_only(bundle):
    """Naive baseline: run the existing per-view sliding window on each
    incoming fragment and pair fragment-local grids by global start.

    The upload slices are big and cut on the stride grid (128-sample blocks),
    so the naive single-view planner keeps every window fully inside a slice
    and drops exactly the canonical windows that cross a slice seam.
    """
    n, hop = bundle["n_win"], bundle["hop"]
    seam_block = 128
    fragments: list[Fragment] = []
    counter = 0
    for spec in bundle["specs"]:
        rid, length = spec.record_id, spec.length
        boundaries = list(range(0, length, seam_block)) + [length]
        for channel in (0, 1):
            values = bundle["data"][rid][channel]
            for start, end in zip(boundaries, boundaries[1:]):
                if end - start <= 0:
                    continue
                view = tensor((end - start,), values[start:end])
                fragments.append(Fragment(
                    f"bugA-{rid}-c{channel}-{start:03d}-{end:03d}",
                    f"end-bugA-{counter % 2}", rid, channel, start, view))
                counter += 1
    random.Random(77).shuffle(fragments)

    naive_starts = {spec.record_id: {0: set(), 1: set()} for spec in bundle["specs"]}
    for fragment in fragments:
        view = sq_windows(fragment.view, 0, n, step=hop)
        for local_m in range(view.shape[0]):
            global_start = fragment.offset + local_m * hop
            naive_starts[fragment.record_id][fragment.channel].add(global_start)
    bug_specs = []
    for spec in bundle["specs"]:
        paired = sorted(naive_starts[spec.record_id][0]
                        & naive_starts[spec.record_id][1])
        bug_specs.append(RecordSpec(spec.record_id, spec.length, tuple(paired)))
    source = FragmentSource(bundle["specs"], fragments)
    result = run_coherence_batch(bundle["cfg"], bug_specs, source)
    return result, fragments, bug_specs


def build_bug_c_attribution(ref_result, fragments):
    """Correct forward result, but gradients scattered with fragment-local
    indices treated as record-global (offset forgotten)."""
    lengths = {}
    for f in fragments:
        lengths[f.record_id] = max(lengths.get(f.record_id, 0), f.offset + f.length)
    bug_map = {rid: ([0.0] * length, [0.0] * length) for rid, length in lengths.items()}
    for f in fragments:
        true_grad = ref_result.gradients[f.record_id][f.channel]
        target = bug_map[f.record_id][f.channel]
        for i in range(f.length):
            target[i] += true_grad[f.offset + i]
    return replace(ref_result, gradients=bug_map, end_gradients={})


# --------------------------------------------------------------------------- #
# Main verification
# --------------------------------------------------------------------------- #
class Report:
    def __init__(self, profile):
        self.profile = profile
        self.checks: list[dict] = []
        self.metrics: dict = {}

    def check(self, name, condition, **detail):
        ok = bool(condition)
        self.checks.append({"name": name, "ok": ok, "detail": _jsonable(detail)})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (
            f" :: {_brief(detail)}" if detail else ""))
        return ok


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return repr(value)


def _brief(detail):
    parts = []
    for key, value in detail.items():
        if isinstance(value, float):
            parts.append(f"{key}={value:.3e}")
        elif isinstance(value, (list, tuple)) and len(str(value)) > 80:
            parts.append(f"{key}=<{len(value)} items>")
        else:
            text = repr(value)
            parts.append(f"{key}={text[:80]}")
    return " ".join(parts)


def run_checks(profile: str = "full") -> dict:
    fast = profile == "fast"
    report = Report(profile)
    bundle = build_experiment(fast=fast)
    cfg, ref = bundle["cfg"], bundle["ref"]
    print(f"Profile={profile} floor={bundle['floor']:.12g} "
          f"valid_bins={ref.valid_bins} loss={ref.loss:.12g}")

    # 0) Existing Stride Quay workflows still pass (no regression).
    try:
        import example  # noqa: E402
        workflow_results = {name: work() for name, work in example.WORKFLOWS.items()}
        baseline_ok = len(workflow_results) == 10
        report.check("baseline_ten_workflows", baseline_ok,
                     workflows=sorted(workflow_results))
        report.metrics["baseline_workflows"] = sorted(workflow_results)
    except Exception as exc:  # noqa: BLE001
        report.check("baseline_ten_workflows", False, error=repr(exc))

    # 1) Independent brute-force reference agrees with the library kernel.
    indep = independent_reference(bundle, bundle["floor"])
    coh_max = max(abs(a - b) for a, b in zip(indep["coherence"], ref.coherence))
    loss_diff = abs(indep["loss"] - ref.loss)
    report.check("independent_reference_math",
                 coh_max < 1e-10 and loss_diff < 1e-10
                 and indep["mask"] == list(ref.valid_mask),
                 coherence_max_abs=coh_max, loss_abs=loss_diff,
                 independent_loss=indep["loss"], library_loss=ref.loss,
                 independent_C=indep["coherence"], library_C=list(ref.coherence),
                 mask=list(ref.valid_mask))
    report.metrics["independent_reference"] = {
        "loss": indep["loss"], "loss_abs_error": loss_diff,
        "coherence_max_abs": coh_max, "coherence": indep["coherence"],
        "mask": indep["mask"], "valid_bins": indep["valid_bins"],
    }

    if fast:
        # Compact invariance matrix for the smoke profile.
        frags = build_fragments(bundle, plan="random",
                                view_modes=("contiguous", "strided2", "select_parent"),
                                seed=11, shuffle_arrival=True)
        auditor = ReadAuditor()
        shard = run_sharded_batch(cfg, bundle["specs"], frags, auditor=auditor)
        inv = assert_invariance(ref, shard)
        report.check("fast_shard_invariance", True, **inv)
        report.metrics["invariance"] = {"fast_shard": inv}
        gd = gradcheck_exhaustive() if not fast else None
        if gd:
            report.check("gradcheck_exhaustive", gd["max_abs_error_default"] < 1e-6, **gd)
        report.metrics["gradcheck"] = gd or {"skipped": "fast profile"}
        report.metrics["checks"] = report.checks
        report.metrics["ok"] = all(c["ok"] for c in report.checks)
        return report.metrics

    # 2) Full invariance matrix: cuts / arrival order / views / weighting.
    invariance = {}
    frags_r1 = build_fragments(bundle, plan="random", view_modes=("contiguous",),
                              seed=11, shuffle_arrival=False, end_count=3, id_prefix="r1")
    before_r1 = snapshot_fragments(frags_r1)
    auditor_r1 = ReadAuditor()
    r1 = run_sharded_batch(cfg, bundle["specs"], frags_r1, auditor=auditor_r1)
    invariance["shard_tiles_contiguous"] = assert_invariance(ref, r1)
    report.check("invariance_shard_tiles", True, **invariance["shard_tiles_contiguous"])

    frags_r2 = list(frags_r1)
    rng_order = random.Random(555)
    rng_order.shuffle(frags_r2)
    r2 = run_sharded_batch(cfg, bundle["specs"], frags_r2)
    invariance["arrival_shuffled"] = assert_invariance(ref, r2)
    report.check("invariance_arrival_order", True, **invariance["arrival_shuffled"])

    frags_r3 = build_fragments(
        bundle, plan="random",
        view_modes=("contiguous", "select_parent", "offset_storage", "strided2"),
        seed=22, shuffle_arrival=True, end_count=4, id_prefix="r3")
    r3 = run_sharded_batch(cfg, bundle["specs"], frags_r3)
    invariance["mixed_tensor_views"] = assert_invariance(ref, r3)
    report.check("invariance_readable_views", True, **invariance["mixed_tensor_views"])

    frags_r4 = build_fragments(bundle, plan="fixed37",
                               view_modes=("offset_storage", "strided2"),
                               seed=33, shuffle_arrival=True, end_count=2, id_prefix="r4")
    r4 = run_sharded_batch(cfg, bundle["specs"], frags_r4)
    invariance["fixed_cuts_strided"] = assert_invariance(ref, r4)
    report.check("invariance_fixed_cuts", True, **invariance["fixed_cuts_strided"])

    # Variant-vs-variant consistency (different partitions among shards).
    invariance["r3_vs_r1"] = assert_invariance(r1, r3)
    report.check("invariance_cross_variant", True, **invariance["r3_vs_r1"])
    report.metrics["invariance"] = invariance

    # Immutability of original fragments after training.
    unchanged = fragments_unchanged(frags_r1, before_r1)
    report.check("fragments_not_mutated", unchanged)

    # Read-only positional audit: exactly the accepted window samples read.
    expected_reads = 2 * bundle["n_win"] * len(r1.window_keys)
    audit_ok = auditor_r1.total_reads == expected_reads
    fid_map = {f.fragment_id: (f.record_id, f.channel, f.offset) for f in frags_r1}
    value_mismatch = 0
    for fid, local, value in auditor_r1.events:
        rid, channel, offset = fid_map[fid]
        if value != bundle["data"][rid][channel][offset + local]:
            value_mismatch += 1
    report.check("read_audit_only_window_positions", audit_ok and value_mismatch == 0,
                 total_reads=auditor_r1.total_reads, expected_reads=expected_reads,
                 value_mismatches=value_mismatch,
                 fragments_touched=len(auditor_r1.per_fragment))
    report.metrics["read_audit"] = {
        "total_reads": auditor_r1.total_reads, "expected_reads": expected_reads,
        "value_mismatches": value_mismatch,
        "fragments_touched": len(auditor_r1.per_fragment),
    }

    # End/fragment gradient delivery matches dense coordinate gradients.
    delivery_ok = True
    delivery_details = {"fragments": len(frags_r1)}
    for fragment in frags_r1:
        delivered = r1.end_gradients[fragment.end_id][fragment.fragment_id]
        dense = r1.gradients[fragment.record_id][fragment.channel]
        expected = [dense[fragment.offset + i] for i in range(fragment.length)]
        if delivered != expected:
            delivery_ok = False
        if len(delivered) != fragment.length:
            delivery_ok = False
    report.check("end_gradient_delivery_coordinates", delivery_ok, **delivery_details)

    # 3) Samples outside every participating window have exactly zero gradient.
    union = {spec.record_id: {0: set(), 1: set()} for spec in bundle["specs"]}
    for rid, origin in ref.window_keys:
        for channel in (0, 1):
            union[rid][channel].update(range(origin, origin + bundle["n_win"]))
    zero_violations = []
    outside_count = 0
    for spec in bundle["specs"]:
        rid = spec.record_id
        for channel in (0, 1):
            grad = ref.gradients[rid][channel]
            for p in range(spec.length):
                if p not in union[rid][channel]:
                    outside_count += 1
                    if grad[p] != 0.0:
                        zero_violations.append((rid, channel, p, grad[p]))
    report.check("unused_sample_gradients_exactly_zero", not zero_violations,
                 outside_positions=outside_count, violations=len(zero_violations),
                 first_violations=zero_violations[:5])
    report.metrics["zero_participation"] = {
        "outside_positions": outside_count, "violations": len(zero_violations)}

    # 4) No valid target frequency -> loss and ALL gradients exactly zero.
    cfg_nofreq = replace(cfg, power_floor=1e12)
    ref_nofreq = run_whole_reference(cfg_nofreq, bundle["specs"], bundle["tensor_data"])
    frags_nf = build_fragments(bundle, plan="random", seed=61, id_prefix="nf")
    shard_nofreq = run_sharded_batch(cfg_nofreq, bundle["specs"], frags_nf)
    all_zero = all(
        g == 0.0 for rid in ref_nofreq.gradients for g in ref_nofreq.gradients[rid][0]
    ) and all(
        g == 0.0 for rid in ref_nofreq.gradients for g in ref_nofreq.gradients[rid][1]
    )
    delivery_zero = all(
        all(v == 0.0 for v in frag_grad)
        for end_map in shard_nofreq.end_gradients.values()
        for frag_grad in end_map.values()
    )
    report.check("no_valid_frequency_zero_loss_and_grad",
                 ref_nofreq.loss == 0.0 and shard_nofreq.loss == 0.0
                 and ref_nofreq.valid_bins == () and all_zero and delivery_zero,
                 ref_loss=ref_nofreq.loss, shard_loss=shard_nofreq.loss,
                 all_dense_grad_zero=all_zero, all_end_delivery_zero=delivery_zero)

    # 5) No complete window (other channel entirely missing) -> zeros.
    only_ch0 = []
    for spec in bundle["specs"]:
        seg = bundle["data"][spec.record_id][0]
        only_ch0.append(Fragment(
            f"nw-{spec.record_id}-c0", "end-nw", spec.record_id, 0, 0,
            tensor((spec.length,), seg)))
    nw_result = run_sharded_batch(cfg, bundle["specs"], only_ch0)
    nw_zero = nw_result.loss == 0.0 and nw_result.stats["valid_windows"] == 0 and all(
        g == 0.0 for rid in nw_result.gradients for g in nw_result.gradients[rid][0]
    ) and all(
        g == 0.0 for rid in nw_result.gradients for g in nw_result.gradients[rid][1]
    )
    report.check("no_complete_window_zero_output", nw_zero,
                 valid_windows=nw_result.stats["valid_windows"],
                 invalid=nw_result.stats["invalid_windows"])

    # 6) Missing-sample gap + cross-seam windows: shard vs coverage reference.
    gap_fragments = build_gap_fragments(bundle)
    missing = {("rec01", 1): [(100, 140)]}
    gap_source_ref = CoverageSource(bundle["specs"], bundle["data"], missing)
    gap_ref = run_coherence_batch(cfg, bundle["specs"], gap_source_ref)
    gap_auditor = ReadAuditor()
    gap_shard = run_sharded_batch(cfg, bundle["specs"], gap_fragments, auditor=gap_auditor)
    gap_inv = assert_invariance(gap_ref, gap_shard)
    report.check("gap_cross_seam_invariance", True, **gap_inv)
    expected_invalid = {("rec01", o) for o in (48, 64, 80, 96, 112, 128)}
    actual_invalid = {(w.record_id, w.origin) for w in gap_ref.invalid_windows}
    cross_seam_included = ("rec01", 144) in gap_ref.window_keys
    # Routing evidence: window rec01 o=144 channel1 [144,208) crosses seam 150.
    gap_fid_map = {f.fragment_id: (f.record_id, f.channel, f.offset) for f in gap_fragments}
    seam_fragments = set()
    for fid, local, _value in gap_auditor.events:
        rid, channel, offset = gap_fid_map[fid]
        pos = offset + local
        if rid == "rec01" and channel == 1 and 144 <= pos < 208:
            seam_fragments.add(fid)
    gap_reads_ok = gap_auditor.total_reads == 2 * bundle["n_win"] * len(gap_ref.window_keys)
    report.check("gap_window_inclusion_rules",
                 actual_invalid == expected_invalid and cross_seam_included
                 and len(seam_fragments) >= 2 and gap_reads_ok,
                 expected_invalid=sorted(expected_invalid),
                 actual_invalid=sorted(actual_invalid),
                 cross_seam_window_included=cross_seam_included,
                 seam_window_fragments=sorted(seam_fragments),
                 gap_total_reads=gap_auditor.total_reads,
                 gap_expected_reads=2 * bundle["n_win"] * len(gap_ref.window_keys))
    report.metrics["gap"] = {"invariance": gap_inv,
                             "invalid": sorted(actual_invalid),
                             "cross_seam_included": cross_seam_included,
                             "seam_fragment_count": len(seam_fragments)}

    # 7) Exhaustive finite-difference gradient check.
    gd = gradcheck_exhaustive()
    report.check("gradient_finite_difference_all_samples",
                 gd["max_abs_error_default"] < 1e-6
                 and gd["max_abs_error_alt_modes"] < 1e-6, **gd)
    report.metrics["gradcheck"] = gd

    # 8) All three weighting modes remain shard-invariant.
    weighting_inv = {}
    for mode in ("record_equal", "per_record_mse"):
        cfg_m = replace(cfg, weighting=mode)
        ref_m = run_whole_reference(cfg_m, bundle["specs"], bundle["tensor_data"])
        shard_m = run_sharded_batch(cfg_m, bundle["specs"], frags_r3)
        weighting_inv[mode] = assert_invariance(ref_m, shard_m)
        report.check(f"invariance_weighting_{mode}", True, **weighting_inv[mode])
    report.metrics["weighting_invariance"] = weighting_inv

    # 9) Staged diagnosis against three concrete broken baselines.
    diagnoses = {}
    bug_a, bug_a_frags, bug_a_specs = build_bug_a_window_only(bundle)
    diag_a = diagnose_against_reference(ref, bug_a)
    diagnoses["A_window_inclusion"] = diag_a.to_dict()
    report.check("diagnosis_A_localizes_window_stage",
                 diag_a.first_failing_stage == STAGE_WINDOWS,
                 first_stage=diag_a.first_failing_stage,
                 ref_windows=len(ref.window_keys), cand_windows=len(bug_a.window_keys),
                 loss_ref=diag_a.loss_reference, loss_cand=diag_a.loss_candidate,
                 loss_abs=diag_a.loss_abs_error)

    cfg_detrend = replace(cfg, detrend_mean=True)
    bug_b1 = run_whole_reference(cfg_detrend, bundle["specs"], bundle["tensor_data"])
    diag_b1 = diagnose_against_reference(ref, bug_b1)
    diagnoses["B_frequency_detrend"] = diag_b1.to_dict()
    report.check("diagnosis_B_localizes_frequency_stage",
                 diag_b1.first_failing_stage == STAGE_FREQUENCY,
                 first_stage=diag_b1.first_failing_stage,
                 max_coh_abs=diag_b1.frequency_stage.detail["max_coherence_abs_error"],
                 loss_abs=diag_b1.loss_abs_error)

    cfg_2sided = replace(cfg, floor_one_sided=False)
    bug_b2 = run_whole_reference(cfg_2sided, bundle["specs"], bundle["tensor_data"])
    diag_b2 = diagnose_against_reference(ref, bug_b2)
    diagnoses["B_frequency_two_sided_floor"] = diag_b2.to_dict()
    report.check("diagnosis_B2_floor_convention_observed",
                 diag_b2.first_failing_stage in (STAGE_FREQUENCY, STAGE_MATCHED),
                 first_stage=diag_b2.first_failing_stage,
                 mask_ref=list(ref.valid_bins), mask_cand=list(bug_b2.valid_bins),
                 max_coh_abs=diag_b2.frequency_stage.detail.get("max_coherence_abs_error"))

    bug_c = build_bug_c_attribution(ref, frags_r1)
    diag_c = diagnose_against_reference(ref, bug_c)
    diagnoses["C_gradient_attribution"] = diag_c.to_dict()
    report.check("diagnosis_C_localizes_gradient_stage",
                 diag_c.first_failing_stage == STAGE_GRADIENTS,
                 first_stage=diag_c.first_failing_stage,
                 loss_abs=diag_c.loss_abs_error,
                 grad_max_abs=diag_c.gradient_diff.max_abs,
                 grad_max_rel=diag_c.gradient_diff.max_rel,
                 spurious=diag_c.gradient_diff.spurious_nonzero,
                 lost=diag_c.gradient_diff.lost_nonzero)
    report.metrics["diagnosis"] = diagnoses

    # 10) Source-policy scan: training package must not bulk-copy/reconstruct.
    # dict.values() on the coverage index is allowed; only Tensor bulk-read
    # / reassembly APIs are forbidden in the engine layer.
    import re  # noqa: E402
    package_dir = os.path.join(HERE, "stridequay", "coherence")
    forbidden_patterns = {
        r"concatenate\(": "no concatenation of fragments into records",
        r"materialize\(": "no materialization of whole views",
        r"\.view\.values\(\)": "fragment tensor bulk values() is forbidden",
        r"Tensor\([^)]*\)\.values\(\)": "tensor bulk values() is forbidden",
        r"import numpy": "stdlib-only implementation",
    }
    policy_violations = []
    for filename in ("engine.py", "sharded.py", "sources.py", "diagnose.py"):
        text = open(os.path.join(package_dir, filename), encoding="utf-8").read()
        for pattern, why in forbidden_patterns.items():
            if re.search(pattern, text):
                policy_violations.append((filename, pattern, why))
    report.check("no_bulk_copy_or_reconstruction_in_engine", not policy_violations,
                 violations=policy_violations)

    report.metrics.update({
        "experiment": {
            "seed": SEED, "fs": bundle["fs"], "window_length": bundle["n_win"],
            "stride": bundle["hop"], "target_bins": list(bundle["bins"]),
            "target_coherence": list(bundle["targets"]),
            "power_floor": bundle["floor"], "record_lengths": list(bundle["lengths"]),
            "weakest_min_psd": bundle["weakest_psd"],
            "reference_loss": ref.loss,
            "reference_coherence": list(ref.coherence),
            "reference_psd0": list(ref.psd_channel0),
            "reference_psd1": list(ref.psd_channel1),
            "valid_bins": list(ref.valid_bins),
            "valid_mask": list(ref.valid_mask),
            "total_valid_windows": len(ref.window_keys),
        },
        "tolerances": {"loss": LOSS_TOL, "gradient": GRAD_TOL},
        "checks": report.checks,
        "ok": all(c["ok"] for c in report.checks),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
    })
    return report.metrics


def render_markdown(report: dict) -> str:
    exp = report["experiment"]
    lines = [
        "# Stride Quay 批相干度分片训练 — 验收证据",
        "",
        f"- 生成时间(UTC): {report['generated_at']}  Python {report['python']}",
        f"- 结论: **{'全部检查通过' if report['ok'] else '存在失败检查'}** "
        f"({sum(1 for c in report['checks'] if c['ok'])}/{len(report['checks'])})",
        f"- 场景: {len(exp['record_lengths'])} 条记录, 长度 {exp['record_lengths']}, "
        f"fs={exp['fs']} Hz, N={exp['window_length']}, stride={exp['stride']}, "
        f"目标频点 bin={exp['target_bins']}",
        f"- 实验方功率下限(单边 PSD, 动态选取以制造混合门控): "
        f"`{exp['power_floor']:.12g}`; 本批有效目标 bin={exp['valid_bins']}",
        f"- 整段参考损失 L={exp['reference_loss']:.12g}",
        f"- 参考相干度 C={[round(c, 6) for c in exp['reference_coherence']]}",
        f"- 有效窗总数(两路完整): {exp['total_valid_windows']}",
        "",
        "## 1. 检查项",
        "",
        "| 检查 | 结果 | 关键数值 |",
        "| --- | --- | --- |",
    ]
    for check in report["checks"]:
        detail = check["detail"]
        key_numbers = []
        for key in ("loss_abs_error", "loss_rel_error", "grad_max_abs", "grad_max_rel",
                    "coherence_max_abs", "max_abs_error_default",
                    "max_abs_error_alt_modes", "total_reads", "expected_reads",
                    "outside_positions", "violations", "first_stage",
                    "max_coh_abs", "spurious", "lost", "seam_fragment_count"):
            if key in detail and isinstance(detail[key], (int, float)):
                key_numbers.append(f"{key}={detail[key]:.3g}" if isinstance(detail[key], float)
                                   else f"{key}={detail[key]}")
        lines.append(
            f"| {check['name']} | {'PASS' if check['ok'] else 'FAIL'} | "
            f"{'; '.join(key_numbers[:6])} |"
        )
    inv = report.get("invariance", {})
    if inv:
        lines += ["", "## 2. 分片/顺序/视图不变量（对整段参考）", "",
                  "| 表示 | 损失绝对误差 | 损失相对误差 | 梯度最大绝对误差 | 梯度最大相对误差 | 梯度不一致坐标 |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for name, m in inv.items():
            lines.append(
                f"| {name} | {m['loss_abs_error']:.3e} | {m['loss_rel_error']:.3e} | "
                f"{m['grad_max_abs']:.3e} | {m['grad_max_rel']:.3e} | {m['grad_mismatches']} |"
            )
    diag = report.get("diagnosis", {})
    if diag:
        lines += ["", "## 3. 三阶段差异定位（真实跑出来的错误基线）", ""]
        title = {
            "A_window_inclusion": "A. 只看传入单个片段视图的旧滑窗（窗是否纳入）",
            "B_frequency_detrend": "B1. 去均值/去趋势的频点口径（频点结果）",
            "B_frequency_two_sided_floor": "B2. 功率下限按双边 PSD 计（频点门控）",
            "C_gradient_attribution": "C. 梯度用片段局部下标、漏加原位置偏移（梯度归属）",
        }
        for name, d in diag.items():
            lines += [f"### {title.get(name, name)}", "",
                      f"- 首个分歧阶段: **{d['first_failing_stage']}**; "
                      f"损失 ref={d['loss_reference']:.12g} cand={d['loss_candidate']:.12g} "
                      f"(abs={d['loss_abs_error']:.3e}, rel={d['loss_rel_error']:.3e})",
                      f"- 窗阶段: {d['window_stage']['message']}",
                      f"- 频点阶段: {d['frequency_stage']['message']}",
                      f"- 梯度阶段: {d['gradient_stage']['message']}",
                      f"- 处置含义: {d['recommendation']}", ""]
    lines += ["## 4. 独立参考与梯度校验", "",
              f"- 独立暴力 Welch 与库内核相干度最大差: "
              f"{report['independent_reference']['coherence_max_abs']:.3e}; "
              f"损失差: {report['independent_reference']['loss_abs_error']:.3e}",
              f"- 全样本中心差分梯度最大误差(默认口径): "
              f"{report['gradcheck']['max_abs_error_default']:.3e} "
              f"({report['gradcheck']['checked_coordinates']} 坐标, eps="
              f"{report['gradcheck']['eps']}); 另两种权重模式: "
              f"{report['gradcheck']['max_abs_error_alt_modes']:.3e}",
              f"- 只读审计: {report['read_audit']['total_reads']} 次单点读取 vs "
              f"期望 {report['read_audit']['expected_reads']}（=2·N·有效窗），"
              f"取值不符 {report['read_audit']['value_mismatches']} 次。",
              "",
              "> 阈值口径: 损失绝对或相对误差 ≤ 1e-8；梯度绝对或相对误差 ≤ 1e-6。",
              ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="small smoke profile")
    parser.add_argument("--json", default=os.path.join(ARTIFACT_DIR, "coherence_verification.json"))
    args = parser.parse_args(argv)
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    report = run_checks("fast" if args.fast else "full")
    with open(args.json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
    if not args.fast:
        md_path = os.path.join(ARTIFACT_DIR, "coherence_verification.md")
        with open(md_path, "w", encoding="utf-8") as handle:
            handle.write(render_markdown(report))
        print(f"\nWrote {args.json}")
        print(f"Wrote {md_path}")
    print("\n===== DIAGNOSIS TEXTS =====")
    for name, d in report.get("diagnosis", {}).items():
        print(f"\n--- {name} ---\n" + _diagnosis_text(d))
    print("\nOVERALL:", "ALL CHECKS PASSED" if report["ok"] else "CHECKS FAILED")
    return 0 if report["ok"] else 1


def _diagnosis_text(d):
    return (
        f"first failing stage : {d['first_failing_stage']}\n"
        f"loss abs/rel        : {d['loss_abs_error']:.3e} / {d['loss_rel_error']:.3e}\n"
        f"windows             : {d['window_stage']['message']}\n"
        f"frequency           : {d['frequency_stage']['message']}\n"
        f"gradients           : {d['gradient_stage']['message']}\n"
        f"advice              : {d['recommendation']}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
