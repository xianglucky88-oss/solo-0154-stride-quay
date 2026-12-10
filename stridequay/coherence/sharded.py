"""Sharded training entry point.

Fragments stay at their endpoints.  This module only builds the coordinate
routing source, runs the shared kernel, and maps the dense
``(record, channel, original position)`` gradients back onto each fragment
and endpoint.  It never copies fragments or reconstructs a full two-channel
record.
"""
from __future__ import annotations

from typing import Sequence

from .engine import BatchResult, run_coherence_batch
from .spec import CoherenceConfig, Fragment, RecordSpec
from .sources import FragmentSource, ReadAuditor


def build_end_gradients(
    gradients: dict[str, tuple[list[float], list[float]]],
    fragments: Sequence[Fragment],
) -> dict[str, dict[str, list[float]]]:
    """Map dense coordinate gradients onto each fragment's local indices.

    ``delivery[end_id][fragment_id]`` is a list aligned with the fragment's
    logical samples; local index ``i`` carries the gradient of original
    position ``fragment.offset + i``.  Overlapping redundant fragments receive
    the same global-position gradient independently (each endpoint owns its
    copy of the slice).
    """
    deliveries: dict[str, dict[str, list[float]]] = {}
    for fragment in fragments:
        grad_channel = gradients[fragment.record_id][fragment.channel]
        local = [
            float(grad_channel[fragment.offset + i])
            for i in range(fragment.length)
        ]
        deliveries.setdefault(fragment.end_id, {})[fragment.fragment_id] = local
    return deliveries


def run_sharded_batch(
    config: CoherenceConfig,
    record_specs: Sequence[RecordSpec],
    fragments: Sequence[Fragment],
    *,
    auditor: ReadAuditor | None = None,
    compute_gradients: bool = True,
) -> BatchResult:
    """Run the batch coherence objective from uploaded fragments."""
    source = FragmentSource(record_specs, fragments, auditor=auditor)
    result = run_coherence_batch(
        config, record_specs, source, compute_gradients=compute_gradients
    )
    if compute_gradients:
        result.end_gradients = build_end_gradients(result.gradients, fragments)
    result.stats["fragment_count"] = len(fragments)
    result.stats["end_count"] = len({fragment.end_id for fragment in fragments})
    if auditor is not None:
        result.stats["data_reads"] = auditor.total_reads
    return result
