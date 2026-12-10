"""Shared Welch coherence kernel and analytic per-sample gradients.

The same :func:`run_coherence_batch` implementation backs the public
whole-record validation reference and the fragmented training path.  Window
candidates are planned from the per-record origins in canonical order
(record order, origin order); fragment arrival order and tensor layouts never
enter the arithmetic order.

Math (all in float64 / Python floats)::

    z_c[m,n] = w[n] * x_c[r, o_m + n]                 (DC kept, no detrend)
    X_c[m,k] = sum_n z_c[m,n] exp(-2 pi i k n / N)
    p_c[m,k] = q_k * |X_c[m,k]|^2 / (fs * sum w^2)   (one-sided PSD periodogram)
    p_xy[m,k] = q_k * X_0[m,k] * conj(X_1[m,k]) / D
    P_c[k]   = sum_m mu_m p_c[m,k]                    (batch weighted Welch)
    Q[k]     = sum_m mu_m p_xy[m,k]
    C[k]     = |Q[k]|^2 / (P_0[k] P_1[k])

where ``q_k = 1`` at DC and Nyquist (even N) and ``2`` otherwise.  A target
bin is delivered only when ``P_0[k] > floor`` and ``P_1[k] > floor`` (strict,
single-sided PSD, both channels).  The loss is the mean squared error over
those valid target bins (or over valid record/bin pairs in
``per_record_mse`` mode).  The backward pass is the exact adjoint of the
operators above and scatters ``dL/dx`` to ``(record, channel, position)``.
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

from .spec import (
    WEIGHT_PER_RECORD_MSE,
    WEIGHT_RECORD_EQUAL,
    WEIGHT_WINDOW_EQUAL,
    CoherenceConfig,
    RecordSpec,
)
from .sources import SampleSource


@dataclass(frozen=True, slots=True)
class InvalidWindow:
    record_id: str
    origin: int
    missing_channels: tuple[int, ...]


@dataclass(slots=True)
class BatchResult:
    """Forward metrics and coordinate-addressed gradients of one batch."""

    loss: float
    weighting: str
    bins: tuple[int, ...]
    frequencies_hz: tuple[float, ...]
    target_coherence: tuple[float, ...]
    coherence: tuple[float, ...]
    psd_channel0: tuple[float, ...]
    psd_channel1: tuple[float, ...]
    cross_real: tuple[float, ...]
    cross_imag: tuple[float, ...]
    valid_mask: tuple[bool, ...]
    valid_bins: tuple[int, ...]
    window_keys: tuple[tuple[str, int], ...]
    invalid_windows: tuple[InvalidWindow, ...]
    gradients: dict[str, tuple[list[float], list[float]]]
    end_gradients: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def valid_count(self) -> int:
        return sum(1 for flag in self.valid_mask if flag)

    def gradient_map(self, record_id: str, channel: int) -> list[float]:
        return self.gradients[record_id][channel]

    def to_metrics(self) -> dict[str, Any]:
        """JSON-safe forward metrics without the (large) gradient arrays."""
        return {
            "loss": self.loss,
            "weighting": self.weighting,
            "bins": list(self.bins),
            "frequencies_hz": list(self.frequencies_hz),
            "target_coherence": list(self.target_coherence),
            "coherence": list(self.coherence),
            "psd_channel0": list(self.psd_channel0),
            "psd_channel1": list(self.psd_channel1),
            "cross_real": list(self.cross_real),
            "cross_imag": list(self.cross_imag),
            "valid_mask": list(self.valid_mask),
            "valid_bins": list(self.valid_bins),
            "window_keys": [list(key) for key in self.window_keys],
            "invalid_windows": [
                {"record_id": w.record_id, "origin": w.origin,
                 "missing_channels": list(w.missing_channels)}
                for w in self.invalid_windows
            ],
            "stats": self.stats,
        }


@dataclass(slots=True)
class _Task:
    index: int
    record_index: int
    record_id: str
    origin: int


@dataclass(slots=True)
class _WindowSpectrum:
    task: _Task
    x0: tuple[float, ...]
    x1: tuple[float, ...]
    z0: tuple[float, ...]
    z1: tuple[float, ...]
    x_dft0: tuple[complex, ...]
    x_dft1: tuple[complex, ...]


def _twiddle_table(window_length: int, bins: Sequence[int]) -> list[tuple[complex, ...]]:
    table = []
    for bin_index in bins:
        row = tuple(
            cmath.exp(-2.0j * math.pi * bin_index * n / window_length)
            for n in range(window_length)
        )
        table.append(row)
    return table


def _dft(tapered: Sequence[float], twiddle_row: Sequence[complex]) -> complex:
    total = 0j
    for sample, twiddle in zip(tapered, twiddle_row):
        total += sample * twiddle
    return total


def _zero_gradients(record_specs: Sequence[RecordSpec]) -> dict[str, tuple[list[float], list[float]]]:
    return {
        record.record_id: ([0.0] * record.length, [0.0] * record.length)
        for record in record_specs
    }


def _empty_result(
    config: CoherenceConfig,
    record_specs: Sequence[RecordSpec],
    *,
    invalid: Sequence[InvalidWindow],
    tasks: Sequence[_Task],
    stats: dict[str, Any],
    reason: str,
) -> BatchResult:
    target_count = len(config.targets)
    return BatchResult(
        loss=0.0,
        weighting=config.weighting,
        bins=config.target_bins,
        frequencies_hz=tuple(t.frequency_hz for t in config.targets),
        target_coherence=tuple(t.target_coherence for t in config.targets),
        coherence=(0.0,) * target_count,
        psd_channel0=(0.0,) * target_count,
        psd_channel1=(0.0,) * target_count,
        cross_real=(0.0,) * target_count,
        cross_imag=(0.0,) * target_count,
        valid_mask=(False,) * target_count,
        valid_bins=(),
        window_keys=tuple((task.record_id, task.origin) for task in tasks),
        invalid_windows=tuple(invalid),
        gradients=_zero_gradients(record_specs),
        stats={**stats, "empty_reason": reason},
    )


def _aggregate(
    spectra: Sequence[_WindowSpectrum],
    weights: Sequence[float],
    beta: Sequence[float],
    j_count: int,
) -> tuple[list[float], list[float], list[complex]]:
    """Weighted Welch averages of one-sided PSDs and cross PSD."""
    psd0 = [0.0] * j_count
    psd1 = [0.0] * j_count
    cross = [0j] * j_count
    for window, mu in zip(spectra, weights):
        for j in range(j_count):
            scale = mu * beta[j]
            x0 = window.x_dft0[j]
            x1 = window.x_dft1[j]
            psd0[j] += scale * (x0.real * x0.real + x0.imag * x0.imag)
            psd1[j] += scale * (x1.real * x1.real + x1.imag * x1.imag)
            cross[j] += scale * (x0 * x1.conjugate())
    return psd0, psd1, cross


def _coherence(psd0: Sequence[float], psd1: Sequence[float], cross: Sequence[complex]):
    coherence = []
    for a, b, q in zip(psd0, psd1, cross):
        denominator = a * b
        coherence.append((q.real * q.real + q.imag * q.imag) / denominator if denominator > 0.0 else 0.0)
    return coherence


def _gate_mask(
    config: CoherenceConfig,
    psd0: Sequence[float],
    psd1: Sequence[float],
    factors: Sequence[float],
) -> list[bool]:
    floor = config.power_floor
    mask = []
    for j, (a, b) in enumerate(zip(psd0, psd1)):
        if config.floor_one_sided:
            gate0, gate1 = a, b
        else:  # diagnostic injection: compare against two-sided PSD
            gate0, gate1 = a / factors[j], b / factors[j]
        # Strict "高于下限" on BOTH channels.
        mask.append(gate0 > floor and gate1 > floor)
    return mask


def _backward_group(
    spectra: Sequence[_WindowSpectrum],
    weights: Sequence[float],
    *,
    config: CoherenceConfig,
    twiddles: Sequence[tuple[complex, ...]],
    beta: Sequence[float],
    psd0: Sequence[float],
    psd1: Sequence[float],
    cross: Sequence[complex],
    coherence: Sequence[float],
    mask: Sequence[bool],
    loss_scale: float,
    gradients: dict[str, tuple[list[float], list[float]]],
) -> None:
    """Exact adjoint of the Welch coherence MSE for one aggregation group."""
    n = config.window_length
    j_count = len(config.targets)
    target_values = [target.target_coherence for target in config.targets]

    g_coh = [0.0] * j_count
    for j in range(j_count):
        if mask[j]:
            g_coh[j] = 2.0 * (coherence[j] - target_values[j]) * loss_scale

    g_psd0 = [0.0] * j_count
    g_psd1 = [0.0] * j_count
    g_cross_re = [0.0] * j_count
    g_cross_im = [0.0] * j_count
    for j in range(j_count):
        if not mask[j]:
            continue
        denominator = psd0[j] * psd1[j]
        if denominator <= 0.0:
            continue
        gc = g_coh[j]
        c_value = coherence[j]
        g_psd0[j] = gc * (-c_value / psd0[j])
        g_psd1[j] = gc * (-c_value / psd1[j])
        g_cross_re[j] = gc * (2.0 * cross[j].real / denominator)
        g_cross_im[j] = gc * (2.0 * cross[j].imag / denominator)

    taper = config.window_weights
    for window, mu in zip(spectra, weights):
        grad_z0 = [0.0] * n
        grad_z1 = [0.0] * n
        dft0 = window.x_dft0
        dft1 = window.x_dft1
        for j in range(j_count):
            if not mask[j]:
                # Adjoints of un-delivered frequency points are exactly zero.
                continue
            a0r, a0i = dft0[j].real, dft0[j].imag
            a1r, a1i = dft1[j].real, dft1[j].imag
            power_adj0 = mu * beta[j] * g_psd0[j]
            power_adj1 = mu * beta[j] * g_psd1[j]
            cross_adj_re = mu * beta[j] * g_cross_re[j]
            cross_adj_im = mu * beta[j] * g_cross_im[j]

            g_x0r = 2.0 * a0r * power_adj0 + cross_adj_re * a1r - cross_adj_im * a1i
            g_x0i = 2.0 * a0i * power_adj0 + cross_adj_re * a1i + cross_adj_im * a1r
            g_x1r = 2.0 * a1r * power_adj1 + cross_adj_re * a0r + cross_adj_im * a0i
            # Z = X0*conj(X1): d(u_z)/d(Im X1) = Im X0, d(v_z)/d(Im X1) = -Re X0.
            g_x1i = 2.0 * a1i * power_adj1 + cross_adj_re * a0i - cross_adj_im * a0r

            twiddle_row = twiddles[j]
            for sample_index in range(n):
                tw = twiddle_row[sample_index]
                # X_r = sum z * Re(T); X_i = sum z * Im(T).
                grad_z0[sample_index] += g_x0r * tw.real + g_x0i * tw.imag
                grad_z1[sample_index] += g_x1r * tw.real + g_x1i * tw.imag

        grad_record0, grad_record1 = gradients[window.task.record_id]
        origin = window.task.origin
        # z[n] = w[n] * u[n], where u is the (possibly mean-detrended) raw
        # window.  For the diagnostic detrend injection u[n] = x[n] - mean(x),
        # whose adjoint is g_x[p] = g_u[p] - mean_n(g_u[n]).
        grad_u0 = [taper[sample_index] * grad_z0[sample_index] for sample_index in range(n)]
        grad_u1 = [taper[sample_index] * grad_z1[sample_index] for sample_index in range(n)]
        if config.detrend_mean:
            mean_grad0 = math.fsum(grad_u0) / n
            mean_grad1 = math.fsum(grad_u1) / n
            grad_x0 = [value - mean_grad0 for value in grad_u0]
            grad_x1 = [value - mean_grad1 for value in grad_u1]
        else:
            grad_x0, grad_x1 = grad_u0, grad_u1
        for sample_index in range(n):
            grad_record0[origin + sample_index] += grad_x0[sample_index]
            grad_record1[origin + sample_index] += grad_x1[sample_index]


def run_coherence_batch(
    config: CoherenceConfig,
    record_specs: Sequence[RecordSpec],
    source: SampleSource,
    *,
    compute_gradients: bool = True,
) -> BatchResult:
    """Compute the batch coherence MSE and coordinate-addressed gradients.

    The function is layout- and arrival-order independent: window tasks are
    planned in canonical order and all reductions walk that order.
    """
    n = config.window_length
    bins = config.target_bins
    j_count = len(config.targets)
    energy = config.window_energy
    normalization = config.fs * energy
    factors = tuple(config.one_sided_factor(b) for b in bins)
    beta = tuple(factor / normalization for factor in factors)
    twiddles = _twiddle_table(n, bins)

    stats: dict[str, Any] = {
        "fs": config.fs,
        "window_length": n,
        "stride": config.stride,
        "target_count": j_count,
        "weighting": config.weighting,
        "detrend_mean": config.detrend_mean,
        "floor_one_sided": config.floor_one_sided,
        "window_energy": energy,
        "psd_normalization": normalization,
    }

    # ---- canonical window plan: completeness is decided per original record ----
    tasks: list[_Task] = []
    invalid: list[InvalidWindow] = []
    candidate_count = 0
    for record_index, record in enumerate(record_specs):
        for origin in record.origins:
            candidate_count += 1
            missing = []
            for channel in (0, 1):
                complete = True
                for offset in range(n):
                    if not source.has(record.record_id, channel, origin + offset):
                        complete = False
                        break
                if not complete:
                    missing.append(channel)
            if missing:
                invalid.append(InvalidWindow(record.record_id, origin, tuple(missing)))
            else:
                tasks.append(_Task(len(tasks), record_index, record.record_id, origin))
    stats["candidate_windows"] = candidate_count
    stats["valid_windows"] = len(tasks)
    stats["invalid_windows"] = len(invalid)
    stats["records"] = len(record_specs)
    stats["records_with_valid_windows"] = len({task.record_id for task in tasks})

    gradients = _zero_gradients(record_specs)

    if j_count == 0:
        return _empty_result(config, record_specs, invalid=invalid, tasks=tasks,
                             stats=stats, reason="no_target_frequency")
    if not tasks:
        return _empty_result(config, record_specs, invalid=invalid, tasks=tasks,
                             stats=stats, reason="no_complete_window")

    # ---- read only the N samples of each accepted window, in canonical order ----
    spectra: list[_WindowSpectrum] = []
    for task in tasks:
        raw0 = [source.read(task.record_id, 0, task.origin + offset) for offset in range(n)]
        raw1 = [source.read(task.record_id, 1, task.origin + offset) for offset in range(n)]
        if config.detrend_mean:
            mean0 = math.fsum(raw0) / n
            mean1 = math.fsum(raw1) / n
            raw0 = [value - mean0 for value in raw0]
            raw1 = [value - mean1 for value in raw1]
        taper = config.window_weights
        z0 = tuple(taper[offset] * raw0[offset] for offset in range(n))
        z1 = tuple(taper[offset] * raw1[offset] for offset in range(n))
        dft0 = tuple(_dft(z0, row) for row in twiddles)
        dft1 = tuple(_dft(z1, row) for row in twiddles)
        spectra.append(_WindowSpectrum(task, tuple(raw0), tuple(raw1), z0, z1, dft0, dft1))

    target_values = [target.target_coherence for target in config.targets]
    window_keys = tuple((task.record_id, task.origin) for task in tasks)

    if config.weighting == WEIGHT_PER_RECORD_MSE:
        return _run_per_record_mse(
            config, record_specs, spectra, twiddles, beta, factors,
            invalid, window_keys, gradients, stats, compute_gradients, target_values,
        )

    # Pooled weighted Welch: window_equal -> mu=1/W; record_equal ->
    # mu=1/(R*M_r) so records are balanced while windows inside a record are
    # equal.
    if config.weighting == WEIGHT_WINDOW_EQUAL:
        weights = [1.0 / len(tasks)] * len(tasks)
    elif config.weighting == WEIGHT_RECORD_EQUAL:
        per_record_counts: dict[str, int] = {}
        for task in tasks:
            per_record_counts[task.record_id] = per_record_counts.get(task.record_id, 0) + 1
        record_count = len(per_record_counts)
        weights = [
            1.0 / (record_count * per_record_counts[task.record_id])
            for task in tasks
        ]
        stats["record_equal_record_count"] = record_count
    else:  # pragma: no cover - guarded by CoherenceConfig
        raise ValueError(f"unsupported weighting {config.weighting!r}")

    psd0, psd1, cross = _aggregate(spectra, weights, beta, j_count)
    coherence = _coherence(psd0, psd1, cross)
    mask = _gate_mask(config, psd0, psd1, factors)
    valid_indices = [j for j, flag in enumerate(mask) if flag]
    valid_bins = tuple(bins[j] for j in valid_indices)

    if not valid_indices:
        # Explicit contract: no valid target frequency -> loss and gradients zero.
        stats["loss_terms"] = 0
        return BatchResult(
            loss=0.0,
            weighting=config.weighting,
            bins=bins,
            frequencies_hz=tuple(t.frequency_hz for t in config.targets),
            target_coherence=tuple(target_values),
            coherence=tuple(coherence),
            psd_channel0=tuple(psd0),
            psd_channel1=tuple(psd1),
            cross_real=tuple(q.real for q in cross),
            cross_imag=tuple(q.imag for q in cross),
            valid_mask=tuple(mask),
            valid_bins=(),
            window_keys=window_keys,
            invalid_windows=tuple(invalid),
            gradients=gradients,
            stats={**stats, "loss_terms": 0, "empty_reason": "no_valid_target_frequency"},
        )

    kv = len(valid_indices)
    loss = math.fsum(
        (coherence[j] - target_values[j]) ** 2 for j in valid_indices
    ) / kv
    stats["loss_terms"] = kv

    if compute_gradients:
        _backward_group(
            spectra, weights,
            config=config, twiddles=twiddles, beta=beta,
            psd0=psd0, psd1=psd1, cross=cross, coherence=coherence, mask=mask,
            loss_scale=1.0 / kv, gradients=gradients,
        )

    return BatchResult(
        loss=loss,
        weighting=config.weighting,
        bins=bins,
        frequencies_hz=tuple(t.frequency_hz for t in config.targets),
        target_coherence=tuple(target_values),
        coherence=tuple(coherence),
        psd_channel0=tuple(psd0),
        psd_channel1=tuple(psd1),
        cross_real=tuple(q.real for q in cross),
        cross_imag=tuple(q.imag for q in cross),
        valid_mask=tuple(mask),
        valid_bins=valid_bins,
        window_keys=window_keys,
        invalid_windows=tuple(invalid),
        gradients=gradients,
        stats=stats,
    )


def _run_per_record_mse(
    config: CoherenceConfig,
    record_specs: Sequence[RecordSpec],
    spectra: Sequence[_WindowSpectrum],
    twiddles: Sequence[tuple[complex, ...]],
    beta: Sequence[float],
    factors: Sequence[float],
    invalid: Sequence[InvalidWindow],
    window_keys: tuple[tuple[str, int], ...],
    gradients: dict[str, tuple[list[float], list[float]]],
    stats: dict[str, Any],
    compute_gradients: bool,
    target_values: Sequence[float],
) -> BatchResult:
    """Per-record Welch coherence; MSE over all valid record/bin pairs."""
    j_count = len(config.targets)
    groups: dict[str, list[int]] = {}
    for index, window in enumerate(spectra):
        groups.setdefault(window.task.record_id, []).append(index)

    group_outputs: list[dict[str, Any]] = []
    total_terms = 0
    total_sse = 0.0
    # First pass: forward per record and count globally-valid terms so the
    # MSE normalization matches the delivered batch loss.
    for record_id, indices in groups.items():
        group_spectra = [spectra[i] for i in indices]
        weights = [1.0 / len(indices)] * len(indices)
        psd0, psd1, cross = _aggregate(group_spectra, weights, beta, j_count)
        coherence = _coherence(psd0, psd1, cross)
        mask = _gate_mask(config, psd0, psd1, factors)
        valid_indices = [j for j, flag in enumerate(mask) if flag]
        total_terms += len(valid_indices)
        total_sse += math.fsum(
            (coherence[j] - target_values[j]) ** 2 for j in valid_indices
        )
        group_outputs.append({
            "record_id": record_id, "indices": indices, "weights": weights,
            "psd0": psd0, "psd1": psd1, "cross": cross,
            "coherence": coherence, "mask": mask, "valid": valid_indices,
        })

    loss = total_sse / total_terms if total_terms else 0.0
    stats["loss_terms"] = total_terms
    stats["per_record_groups"] = len(groups)

    if compute_gradients and total_terms:
        for output in group_outputs:
            if not output["valid"]:
                continue
            group_spectra = [spectra[i] for i in output["indices"]]
            _backward_group(
                group_spectra, output["weights"],
                config=config, twiddles=twiddles, beta=beta,
                psd0=output["psd0"], psd1=output["psd1"], cross=output["cross"],
                coherence=output["coherence"], mask=output["mask"],
                loss_scale=1.0 / total_terms, gradients=gradients,
            )

    # Batch-level reporting arrays: aggregate the record coherences with
    # equal record weight only for observability; the loss above is the
    # per-record-pair MSE defined by this weighting mode.
    if group_outputs:
        coh_avg = [
            math.fsum(out["coherence"][j] for out in group_outputs) / len(group_outputs)
            for j in range(j_count)
        ]
        psd0_avg = [math.fsum(out["psd0"][j] for out in group_outputs) / len(group_outputs)
                    for j in range(j_count)]
        psd1_avg = [math.fsum(out["psd1"][j] for out in group_outputs) / len(group_outputs)
                    for j in range(j_count)]
        cross_avg = [
            sum((out["cross"][j] for out in group_outputs), 0j) / len(group_outputs)
            for j in range(j_count)
        ]
        # A target bin is batch-valid in this reporting view only when every
        # record that has windows passes the floor (AND across records too).
        mask_all = [all(out["mask"][j] for out in group_outputs) for j in range(j_count)]
    else:
        coh_avg = [0.0] * j_count
        psd0_avg = [0.0] * j_count
        psd1_avg = [0.0] * j_count
        cross_avg = [0j] * j_count
        mask_all = [False] * j_count

    valid_bins = tuple(config.target_bins[j] for j, flag in enumerate(mask_all) if flag)
    if total_terms == 0:
        gradients = _zero_gradients(record_specs)
    return BatchResult(
        loss=loss,
        weighting=config.weighting,
        bins=config.target_bins,
        frequencies_hz=tuple(t.frequency_hz for t in config.targets),
        target_coherence=tuple(target_values),
        coherence=tuple(coh_avg),
        psd_channel0=tuple(psd0_avg),
        psd_channel1=tuple(psd1_avg),
        cross_real=tuple(q.real for q in cross_avg),
        cross_imag=tuple(q.imag for q in cross_avg),
        valid_mask=tuple(mask_all),
        valid_bins=valid_bins,
        window_keys=window_keys,
        invalid_windows=tuple(invalid),
        gradients=gradients,
        stats=stats,
    )
