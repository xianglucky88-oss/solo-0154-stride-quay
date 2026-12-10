#!/usr/bin/env python3
"""End-to-end Stride Quay batch coherence demo (stdlib only).

It builds two dual-channel records, cuts each channel into endpoint-held
fragments with arbitrary arrival order and several Stride Quay view layouts,
then shows that the sharded training result (loss + coordinate gradients) is
identical to the whole-record Welch validation reference.

Run:  python3 -B coherence_demo.py
"""
from __future__ import annotations

import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from stridequay import Layout, Storage, Tensor, tensor  # noqa: E402
from stridequay.coherence import (  # noqa: E402
    Fragment,
    ReadAuditor,
    RecordSpec,
    assert_invariance,
    config_from_bins,
    run_sharded_batch,
    run_whole_reference,
)


def hann(n):
    return tuple(0.5 - 0.5 * math.cos(2.0 * math.pi * k / (n - 1)) for k in range(n))


def make_signals(seed, length, n):
    rng = random.Random(seed)
    x0 = [0.25] * length
    x1 = [0.25] * length
    phase = rng.uniform(0, 2 * math.pi)
    for t in range(length):
        # Shared 125 Hz tone (bin 8 at fs=1000, N=64) plus independent noise.
        x0[t] += math.sin(2 * math.pi * 8 * t / n + phase) + 0.25 * rng.gauss(0, 1)
        x1[t] += math.sin(2 * math.pi * 8 * t / n + phase + math.pi / 2) + 0.25 * rng.gauss(0, 1)
    return x0, x1


def view_for(segment, mode):
    length = len(segment)
    if mode == "contiguous":
        return tensor((length,), list(segment))
    if mode == "strided":
        packed = []
        for value in segment:
            packed.extend((value, 0.0))
        return Tensor(Storage(packed), Layout((length,), (2,)))
    pad = 4
    return Tensor(Storage([1.0] * pad + list(segment)),
                  Layout((length,), (1,), offset=pad))


def main():
    fs, n, hop = 1000.0, 64, 16
    bins = (8, 12, 16)
    targets = (0.9, 0.6, 0.8)
    weights = hann(n)
    specs = [
        RecordSpec("demo-rec-1", 256, tuple(range(0, 256 - n + 1, hop))),
        RecordSpec("demo-rec-2", 200, tuple(range(0, 200 - n + 1, hop))),
    ]
    data = {spec.record_id: make_signals(10 + i, spec.length, n)
            for i, spec in enumerate(specs)}
    tensor_data = {rid: (tensor((spec.length,), data[rid][0]),
                         tensor((spec.length,), data[rid][1]))
                   for spec in specs for rid in [spec.record_id]}

    cfg = config_from_bins(fs, n, hop, weights, bins, targets, power_floor=1e-4)
    reference = run_whole_reference(cfg, specs, tensor_data)

    # Upload slices: random cuts, two endpoints, mixed readable views,
    # arrival order deliberately shuffled.
    rng = random.Random(2026)
    fragments = []
    modes = ("contiguous", "offset", "strided")
    counter = 0
    for spec in specs:
        rid = spec.record_id
        for channel in (0, 1):
            values = data[rid][channel]
            pos = 0
            while pos < spec.length:
                step = rng.randint(48, 96)
                end = min(spec.length, pos + step)
                segment = values[pos:end]
                fragments.append(Fragment(
                    fragment_id=f"demo-{rid}-c{channel}-{pos}-{end}",
                    end_id=f"endpoint-{counter % 2}",
                    record_id=rid, channel=channel, offset=pos,
                    view=view_for(segment, modes[counter % len(modes)]),
                ))
                counter += 1
                pos = end
    rng.shuffle(fragments)

    auditor = ReadAuditor()
    sharded = run_sharded_batch(cfg, specs, fragments, auditor=auditor)
    metrics = assert_invariance(reference, sharded)

    output = {
        "config": {"fs": fs, "window_length": n, "stride": hop,
                   "target_bins": list(bins), "target_coherence": list(targets),
                   "power_floor": cfg.power_floor},
        "whole_reference": reference.to_metrics(),
        "sharded": {
            "loss": sharded.loss,
            "valid_bins": list(sharded.valid_bins),
            "window_count": len(sharded.window_keys),
            "fragment_count": len(fragments),
            "end_count": len({f.end_id for f in fragments}),
            "data_reads": auditor.total_reads,
        },
        "invariance_metrics": metrics,
        "gradient_lengths": {
            rid: [len(reference.gradients[rid][0]), len(reference.gradients[rid][1])]
            for rid in reference.gradients
        },
        "unused_tail_zero_gradient": {
            # demo-rec-2 last origin is 128 -> last window covers 128..191;
            # positions 192..199 belong to no window and must stay exactly 0.
            "demo-rec-2_channel0_positions_192_199":
                reference.gradients["demo-rec-2"][0][192:200],
            "demo-rec-2_channel1_positions_192_199":
                reference.gradients["demo-rec-2"][1][192:200],
        },
    }
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
    print("\nDEMO OK: sharded loss/gradients match the whole-record reference "
          f"(loss abs={metrics['loss_abs_error']:.2e}, "
          f"grad max abs={metrics['grad_max_abs']:.2e}).", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
