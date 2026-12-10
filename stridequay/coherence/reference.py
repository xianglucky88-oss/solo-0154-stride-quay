"""Public whole-segment validation reference.

This is the same kernel used by the sharded path, fed by complete records.
For an independent mathematical check the verification script also contains
a from-scratch brute-force Welch implementation and central-difference
gradient checks.
"""
from __future__ import annotations

from typing import Any, Sequence

from .engine import BatchResult, run_coherence_batch
from .spec import CoherenceConfig, RecordSpec
from .sources import WholeRecordSource


def run_whole_reference(
    config: CoherenceConfig,
    record_specs: Sequence[RecordSpec],
    channel_data: dict[str, tuple[Any, Any]],
    *,
    compute_gradients: bool = True,
) -> BatchResult:
    """Run the public Welch coherence validation on complete records."""
    source = WholeRecordSource(record_specs, channel_data)
    return run_coherence_batch(
        config, record_specs, source, compute_gradients=compute_gradients
    )
