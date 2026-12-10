"""Contract objects for batch Welch coherence training.

The public validation criterion (see the task specification) is the
retaining-DC, no-detrending Welch magnitude-squared coherence computed with
the experiment-supplied taper.  Every number in this package is produced by
the same window kernel for the whole-record reference and for the fragmented
training path; the two paths only differ in how raw samples are reached
through read-only tensor views.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from ..view import Tensor

#: Pool every complete window of the batch with equal weight (the delivery
#: contract reading of "各记录的有效窗在同一个批次内等权").
WEIGHT_WINDOW_EQUAL = "window_equal"
#: Average windows inside each record first, then give every non-empty record
#: equal weight in the batch spectrum.
WEIGHT_RECORD_EQUAL = "record_equal"
#: One Welch coherence per record; the batch MSE is taken over every valid
#: (record, target-frequency) pair.
WEIGHT_PER_RECORD_MSE = "per_record_mse"

WEIGHTINGS = (WEIGHT_WINDOW_EQUAL, WEIGHT_RECORD_EQUAL, WEIGHT_PER_RECORD_MSE)


def _float_tuple(values: Sequence[Any], name: str) -> tuple[float, ...]:
    try:
        result = tuple(float(v) for v in values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a sequence of numbers") from exc
    if any(not math.isfinite(v) for v in result):
        raise ValueError(f"{name} must contain only finite values")
    return result


def _int_tuple(values: Sequence[Any], name: str, *, minimum: int = 0) -> tuple[int, ...]:
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must contain only integers, got {value!r}")
        if value < minimum:
            raise ValueError(f"{name} entries must be >= {minimum}, got {value}")
        result.append(value)
    return tuple(result)


def grid_frequencies(fs: float, window_length: int) -> tuple[float, ...]:
    """Canonical single-sided DFT grid ``k * fs / N`` for ``k = 0 .. N//2``."""
    if not isinstance(window_length, int) or isinstance(window_length, bool) or window_length < 2:
        raise ValueError("window_length must be an integer >= 2")
    if not math.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be a positive finite number")
    return tuple(k * fs / window_length for k in range(window_length // 2 + 1))


def resolve_target_bin(frequency_hz: float, fs: float, window_length: int) -> int:
    """Map a grid frequency back to its DFT bin, rejecting off-grid points."""
    if not math.isfinite(frequency_hz) or frequency_hz < 0:
        raise ValueError("target frequency must be a non-negative finite number")
    exact = frequency_hz * window_length / fs
    bin_index = int(round(exact))
    if bin_index < 0 or bin_index > window_length // 2:
        raise ValueError(f"frequency {frequency_hz!r} Hz is outside the single-sided grid")
    canonical = bin_index * fs / window_length
    scale = max(1.0, abs(canonical), abs(frequency_hz))
    if abs(frequency_hz - canonical) > 1e-9 * scale:
        raise ValueError(
            f"target frequency {frequency_hz!r} is not on the DFT grid "
            f"(nearest bin {bin_index} -> {canonical!r} Hz)"
        )
    return bin_index


@dataclass(frozen=True, slots=True)
class TargetPoint:
    """One target frequency on the shared grid and its target coherence."""

    frequency_hz: float
    bin: int
    target_coherence: float

    def __post_init__(self) -> None:
        if not isinstance(self.bin, int) or isinstance(self.bin, bool) or self.bin < 0:
            raise ValueError("target bin must be a non-negative integer")
        if not math.isfinite(self.frequency_hz) or self.frequency_hz < 0:
            raise ValueError("target frequency must be non-negative and finite")
        if not math.isfinite(self.target_coherence):
            raise ValueError("target coherence must be finite")


@dataclass(frozen=True, slots=True)
class CoherenceConfig:
    """Batch-common Welch coherence contract.

    ``window_weights`` is the per-sample taper (the experiment-supplied window
    weights), not the aggregation weight of a segment.  The delivered口径
    always keeps DC (bin 0), never detrends, and gates the single-sided PSD
    with a strict ``> power_floor`` on *both* channels.

    ``detrend_mean`` / ``floor_one_sided`` are diagnostic injection switches
    used by the staged-diagnosis harness to reproduce the classic wrong
    frequency convention; the public delivery path keeps the defaults.
    """

    fs: float
    window_length: int
    stride: int
    window_weights: tuple[float, ...]
    frequency_grid_hz: tuple[float, ...]
    targets: tuple[TargetPoint, ...]
    power_floor: float
    weighting: str = WEIGHT_WINDOW_EQUAL
    detrend_mean: bool = False
    floor_one_sided: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.fs) or self.fs <= 0:
            raise ValueError("fs must be a positive finite number")
        if (not isinstance(self.window_length, int) or isinstance(self.window_length, bool)
                or self.window_length < 2):
            raise ValueError("window_length must be an integer >= 2")
        if (not isinstance(self.stride, int) or isinstance(self.stride, bool)
                or self.stride < 1):
            raise ValueError("stride must be a positive integer")
        weights = _float_tuple(self.window_weights, "window_weights")
        if len(weights) != self.window_length:
            raise ValueError(
                f"window_weights length {len(weights)} != window_length {self.window_length}"
            )
        object.__setattr__(self, "window_weights", weights)
        grid = _float_tuple(self.frequency_grid_hz, "frequency_grid_hz")
        canonical_grid = grid_frequencies(self.fs, self.window_length)
        if len(grid) != len(canonical_grid):
            raise ValueError(
                "frequency_grid_hz must be the single-sided DFT grid with "
                f"{len(canonical_grid)} entries for N={self.window_length}"
            )
        for got, expected in zip(grid, canonical_grid):
            if abs(got - expected) > 1e-9 * max(1.0, abs(expected)):
                raise ValueError(
                    f"frequency grid is not k*fs/N: got {got!r}, expected {expected!r}"
                )
        object.__setattr__(self, "frequency_grid_hz", grid)
        if not isinstance(self.targets, tuple):
            object.__setattr__(self, "targets", tuple(self.targets))
        for target in self.targets:
            if not isinstance(target, TargetPoint):
                raise ValueError("targets must be TargetPoint instances")
            if target.bin > self.window_length // 2:
                raise ValueError(f"target bin {target.bin} is outside the single-sided grid")
            expected_freq = target.bin * self.fs / self.window_length
            if abs(target.frequency_hz - expected_freq) > 1e-9 * max(1.0, expected_freq):
                raise ValueError(
                    f"TargetPoint frequency {target.frequency_hz!r} does not match "
                    f"bin {target.bin} ({expected_freq!r} Hz)"
                )
        if not math.isfinite(self.power_floor) or self.power_floor < 0:
            raise ValueError("power_floor must be a non-negative finite number")
        if self.weighting not in WEIGHTINGS:
            raise ValueError(f"weighting must be one of {WEIGHTINGS}, got {self.weighting!r}")

    @property
    def target_bins(self) -> tuple[int, ...]:
        return tuple(target.bin for target in self.targets)

    @property
    def window_energy(self) -> float:
        """``sum_n w[n]^2`` -- the Welch taper energy normalization."""
        return math.fsum(w * w for w in self.window_weights)

    def one_sided_factor(self, bin_index: int) -> float:
        """PSD multiplier: 1 at DC and (even N) Nyquist, 2 elsewhere."""
        if bin_index == 0:
            return 1.0
        if self.window_length % 2 == 0 and bin_index == self.window_length // 2:
            return 1.0
        return 2.0


def config_from_bins(
    fs: float,
    window_length: int,
    stride: int,
    window_weights: Sequence[float],
    target_bins: Sequence[int],
    target_coherence: Sequence[float],
    power_floor: float,
    *,
    weighting: str = WEIGHT_WINDOW_EQUAL,
    detrend_mean: bool = False,
    floor_one_sided: bool = True,
) -> CoherenceConfig:
    """Build a config from DFT bin indices and parallel target coherences."""
    bins = _int_tuple(target_bins, "target_bins", minimum=0)
    coherences = _float_tuple(target_coherence, "target_coherence")
    if len(bins) != len(coherences):
        raise ValueError("target_bins and target_coherence must have the same length")
    grid = grid_frequencies(fs, window_length)
    targets = tuple(
        TargetPoint(frequency_hz=grid[b], bin=b, target_coherence=t)
        for b, t in zip(bins, coherences)
    )
    return CoherenceConfig(
        fs=fs,
        window_length=window_length,
        stride=stride,
        window_weights=tuple(window_weights),
        frequency_grid_hz=grid,
        targets=targets,
        power_floor=power_floor,
        weighting=weighting,
        detrend_mean=detrend_mean,
        floor_one_sided=floor_one_sided,
    )


@dataclass(frozen=True, slots=True)
class RecordSpec:
    """Per-record window-grid origins (authoritative candidate starts).

    Origins are original sample indices inside the record; the batch-common
    stride is retained for grid construction and diagnostics.  A candidate is
    accepted only when both channels own every sample of the full window in
    the original record.
    """

    record_id: str
    length: int
    origins: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.record_id, str) or not self.record_id:
            raise ValueError("record_id must be a non-empty string")
        if (not isinstance(self.length, int) or isinstance(self.length, bool) or self.length <= 0):
            raise ValueError("record length must be a positive integer")
        origins = _int_tuple(self.origins, "origins", minimum=0)
        object.__setattr__(self, "origins", origins)


@dataclass(frozen=True, slots=True)
class Fragment:
    """One uploaded slice living at one endpoint.

    ``view`` is a 1-D Stride Quay tensor whose *logical* coordinate ``i`` maps
    to the original record position ``offset + i``.  The view may be
    contiguous, offset into a larger storage, strided, reversed-in-storage or
    otherwise aliased; reads always go through ``Tensor.at`` so the physical
    layout never affects the result.  Fragments are never mutated.
    """

    fragment_id: str
    end_id: str
    record_id: str
    channel: int
    offset: int
    view: Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.fragment_id, str) or not self.fragment_id:
            raise ValueError("fragment_id must be a non-empty string")
        if not isinstance(self.end_id, str) or not self.end_id:
            raise ValueError("end_id must be a non-empty string")
        if not isinstance(self.record_id, str) or not self.record_id:
            raise ValueError("record_id must be a non-empty string")
        if self.channel not in (0, 1):
            raise ValueError("channel must be 0 or 1 (the two pickups)")
        if isinstance(self.offset, bool) or not isinstance(self.offset, int) or self.offset < 0:
            raise ValueError("fragment offset must be a non-negative integer")
        if not isinstance(self.view, Tensor):
            raise ValueError("fragment view must be a stridequay Tensor")
        if len(self.view.shape) != 1:
            raise ValueError("fragment views must be one-dimensional")

    @property
    def length(self) -> int:
        return self.view.shape[0]

    @property
    def end(self) -> int:
        """Exclusive original-position end covered by this fragment."""
        return self.offset + self.length
