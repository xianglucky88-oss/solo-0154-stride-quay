"""Magnitude-squared coherence loss across record slices kept at their own end.

Two one-dimensional signals may each be sliced into several pieces.  The pieces
stay in their own storage together with the original sampling position of their
first sample.  Analysis windows are laid out on those original positions, so a
window is counted whenever both ends cover every one of its samples completely,
including windows that overlap each other or cross a slice boundary.  The batch
loss is the mean squared deviation between the magnitude-squared coherence of
the two ends at the requested frequency points and the requested values.  A
frequency point at which either end has no energy is left out.
"""
from dataclasses import dataclass
from math import cos, fsum, isfinite, sin, tau

from .creation import tensor
from .shards import as_shards


@dataclass(frozen=True, slots=True)
class CoherenceLoss:
    """Whole-batch loss, both per-slice gradients, and the counted set."""

    loss: float
    x_gradient: tuple
    y_gradient: tuple
    x_starts: tuple
    y_starts: tuple
    windows: tuple
    frequency_points: tuple

    def __iter__(self):
        yield self.loss
        yield self.x_gradient
        yield self.y_gradient


def _targets(targets):
    """Normalize requested frequency points into ordered ``(point, value)`` pairs."""
    try:
        items = tuple(targets.items())
    except AttributeError:
        try:
            items = tuple(tuple(pair) for pair in targets)
        except TypeError:
            raise ValueError('targets must map frequency points to values') from None
    if not items:
        raise ValueError('at least one target frequency point is required')
    seen = set()
    pairs = []
    for item in items:
        if len(item) != 2:
            raise ValueError('targets must map frequency points to values')
        point, value = item
        if type(point) is not int:
            raise ValueError('target frequency points must be integers')
        if point in seen:
            raise ValueError(f'duplicate target frequency point {point}')
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError('target coherence values must be finite numbers')
        seen.add(point)
        pairs.append((point, float(value)))
    return tuple(pairs)


def _runs(shards):
    """Merge adjacent slices into runs of consecutive original positions.

    Each run is ``(start, samples, owners)``.  ``owners`` records, for every
    sample of the run, the slice index and offset that stored it, so gradients
    can be routed back to the end that owns the sample.  A gap between slices
    stays a gap: a window crossing it is not complete for that end.
    """
    runs = []
    for index, shard in enumerate(shards):
        samples = tuple(shard.view.values())
        if not samples:
            continue
        owners = tuple((index, offset) for offset in range(len(samples)))
        if runs and runs[-1][0] + len(runs[-1][1]) == shard.start:
            runs[-1][1].extend(samples)
            runs[-1][2].extend(owners)
        else:
            runs.append([shard.start, list(samples), list(owners)])
    return tuple((start, tuple(samples), tuple(owners)) for start, samples, owners in runs)


def _window_starts(x_runs, y_runs, width, step):
    """Original positions where both ends fully cover a window of ``width``.

    Starts sit on the record's own position lattice (multiples of ``step``),
    so re-slicing an end never shifts which windows exist.
    """
    starts = []
    for x_start, x_samples, _ in x_runs:
        for y_start, y_samples, _ in y_runs:
            low = max(x_start, y_start)
            high = min(x_start + len(x_samples), y_start + len(y_samples))
            if high - low >= width:
                first = low + (-low) % step
                starts.extend(range(first, high - width + 1, step))
    return tuple(sorted(set(starts)))


def _window(runs, start, width):
    """Samples and owners of the one run of an end that covers ``start`` fully."""
    for run_start, samples, owners in runs:
        if run_start <= start and start + width <= run_start + len(samples):
            local = start - run_start
            return samples[local:local + width], owners[local:local + width]
    raise ValueError(f'window at {start} is not fully covered by one end')


def _zeros(shards):
    return [[0.0] * shard.view.shape[0] for shard in shards]


def coherence_loss(x, y, width, targets, *, step=1):
    """Loss and per-slice gradients for two sliced one-dimensional records.

    ``x`` and ``y`` each describe one end of a record: a tensor whose first
    sample sits at original position zero, a :class:`~stridequay.shards.Shard`,
    or a sequence of shards / ``(start, view)`` pairs.  Slices of one end must
    not overlap.

    Analysis windows of ``width`` samples sit at original positions that are
    multiples of ``step`` and are counted only when both ends cover them
    completely, including windows that overlap each other or cross slice
    boundaries.  For each requested ``(frequency, value)`` target in ``targets``
    the batch magnitude-squared coherence aggregates the window cross spectrum
    and both auto spectra; frequency points where either end has no energy are
    skipped.  The batch loss is the mean squared deviation between the estimated
    coherence and the requested value over the counted points.

    Both ends receive that same whole-batch loss, as they would when training
    on the unsliced signals, together with the loss's gradients with respect to
    their own samples.  Gradients are returned one tensor per slice, in original
    position order; sample values never move between the two ends.
    """
    if type(width) is not int or width < 1:
        raise ValueError('window width must be a positive integer')
    if type(step) is not int or step < 1:
        raise ValueError('window step must be a positive integer')
    target_pairs = _targets(targets)
    for point, _ in target_pairs:
        if not 0 <= point < width:
            raise ValueError(f'frequency point {point} does not lie in [0, {width})')
    x_shards = as_shards(x, name='x')
    y_shards = as_shards(y, name='y')
    x_runs = _runs(x_shards)
    y_runs = _runs(y_shards)
    starts = _window_starts(x_runs, y_runs, width, step)

    tables = {point: tuple((cos(tau * point * n / width), sin(tau * point * n / width))
                           for n in range(width))
              for point, _ in target_pairs}
    value_of = dict(target_pairs)
    power_x = {point: 0.0 for point, _ in target_pairs}
    power_y = {point: 0.0 for point, _ in target_pairs}
    cross_real = {point: 0.0 for point, _ in target_pairs}
    cross_imag = {point: 0.0 for point, _ in target_pairs}
    spectra = []
    for start in starts:
        x_at, x_owners = _window(x_runs, start, width)
        y_at, y_owners = _window(y_runs, start, width)
        window = {}
        for point, _ in target_pairs:
            table = tables[point]
            xr = fsum(a * c for a, (c, _s) in zip(x_at, table))
            xi = -fsum(a * s for a, (_c, s) in zip(x_at, table))
            yr = fsum(b * c for b, (c, _s) in zip(y_at, table))
            yi = -fsum(b * s for b, (_c, s) in zip(y_at, table))
            window[point] = (xr, xi, yr, yi)
            power_x[point] += xr * xr + xi * xi
            power_y[point] += yr * yr + yi * yi
            cross_real[point] += xr * yr + xi * yi
            cross_imag[point] += xi * yr - xr * yi
        spectra.append((window, x_owners, y_owners))

    counted = tuple(point for point, _ in target_pairs
                    if power_x[point] > 0 and power_y[point] > 0)
    x_gradient = _zeros(x_shards)
    y_gradient = _zeros(y_shards)
    if not counted:
        return _result(0.0, x_gradient, x_shards, y_gradient, y_shards, starts, counted)

    coherence = {}
    loss = 0.0
    for point in counted:
        denominator = power_x[point] * power_y[point]
        coherence[point] = (cross_real[point] ** 2 + cross_imag[point] ** 2) / denominator
        loss += (coherence[point] - value_of[point]) ** 2
    loss /= len(counted)

    for window, x_owners, y_owners in spectra:
        for point in counted:
            xr, xi, yr, yi = window[point]
            px, py = power_x[point], power_y[point]
            re, im = cross_real[point], cross_imag[point]
            ms = coherence[point]
            weight = 2.0 * (ms - value_of[point]) / len(counted)
            denominator = px * py
            dxr = weight * (2.0 * (re * yr - im * yi) / denominator - 2.0 * ms * xr / px)
            dxi = weight * (2.0 * (re * yi + im * yr) / denominator - 2.0 * ms * xi / px)
            dyr = weight * (2.0 * (re * xr + im * xi) / denominator - 2.0 * ms * yr / py)
            dyi = weight * (2.0 * (re * xi - im * xr) / denominator - 2.0 * ms * yi / py)
            for local, (c, s) in enumerate(tables[point]):
                owner, offset = x_owners[local]
                x_gradient[owner][offset] += dxr * c - dxi * s
                owner, offset = y_owners[local]
                y_gradient[owner][offset] += dyr * c - dyi * s

    return _result(loss, x_gradient, x_shards, y_gradient, y_shards, starts, counted)


def _result(loss, x_gradient, x_shards, y_gradient, y_shards, starts, counted):
    return CoherenceLoss(
        loss=loss,
        x_gradient=tuple(tensor((len(values),), values) for values in x_gradient),
        y_gradient=tuple(tensor((len(values),), values) for values in y_gradient),
        x_starts=tuple(shard.start for shard in x_shards),
        y_starts=tuple(shard.start for shard in y_shards),
        windows=starts,
        frequency_points=counted,
    )
