"""Stride Quay batch coherence training and whole-record validation.

Public entry points::

    CoherenceConfig / config_from_bins / TargetPoint / RecordSpec / Fragment
    grid_frequencies / resolve_target_bin
    WholeRecordSource / FragmentSource / ReadAuditor
    run_coherence_batch / run_whole_reference / run_sharded_batch
    diagnose_against_reference / assert_invariance / compare_gradient_maps

The sharded and whole-record paths share one Welch kernel; only the read-only
sample source changes.
"""
from .diagnose import (
    DiagnosisReport,
    GradientDiff,
    STAGE_FREQUENCY,
    STAGE_GRADIENTS,
    STAGE_MATCHED,
    STAGE_WINDOWS,
    assert_invariance,
    compare_gradient_maps,
    diagnose_against_reference,
)
from .engine import BatchResult, InvalidWindow, run_coherence_batch
from .reference import run_whole_reference
from .sharded import build_end_gradients, run_sharded_batch
from .sources import FragmentSource, ReadAuditor, WholeRecordSource
from .spec import (
    WEIGHT_PER_RECORD_MSE,
    WEIGHT_RECORD_EQUAL,
    WEIGHT_WINDOW_EQUAL,
    WEIGHTINGS,
    CoherenceConfig,
    Fragment,
    RecordSpec,
    TargetPoint,
    config_from_bins,
    grid_frequencies,
    resolve_target_bin,
)

__all__ = [
    "CoherenceConfig",
    "TargetPoint",
    "RecordSpec",
    "Fragment",
    "grid_frequencies",
    "resolve_target_bin",
    "config_from_bins",
    "WEIGHT_WINDOW_EQUAL",
    "WEIGHT_RECORD_EQUAL",
    "WEIGHT_PER_RECORD_MSE",
    "WEIGHTINGS",
    "SampleSource",
    "WholeRecordSource",
    "FragmentSource",
    "ReadAuditor",
    "BatchResult",
    "InvalidWindow",
    "run_coherence_batch",
    "run_whole_reference",
    "run_sharded_batch",
    "build_end_gradients",
    "DiagnosisReport",
    "GradientDiff",
    "diagnose_against_reference",
    "assert_invariance",
    "compare_gradient_maps",
    "STAGE_WINDOWS",
    "STAGE_FREQUENCY",
    "STAGE_GRADIENTS",
    "STAGE_MATCHED",
]
