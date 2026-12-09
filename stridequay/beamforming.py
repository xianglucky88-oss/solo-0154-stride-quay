"""Distributed complex beamforming learned from per-endpoint calibration frames.

The existing :mod:`stridequay` tensor runtime stores Python ``float`` cells, so
its operators cannot carry complex spectra.  This module adds the missing
complex layer on top of the same project conventions:

* spectra are :class:`ComplexTensor` containers with shape ``(F, T, M)`` --
  frequency bins first, frames second, channels last -- and row-major cells;
* time-domain array recordings are framed with the existing
  :func:`stridequay.windows` view and turned into complex spectra with a
  stdlib DFT (:func:`analyze_array_recording`);
* one complex weight vector ``w[f]`` is shared by every frame of bin ``f``;
* the weights obey the target-direction unit response ``a[f]^H w[f] = 1``
  and minimize the batch mean noise output power plus a positive ridge
  penalty ``lambda * ||w[f]||^2``.  The constrained ridge problem has the
  closed form::

      A_f = S_f / N + lambda I,  S_f = sum_t x[f,t] x[f,t]^H
      q_f = A_f^{-1} a_f,       d_f = a_f^H q_f
      w_f = q_f / d_f

* the supervised mixed-frame result is the mean squared magnitude of the
  complex reconstruction error against a clean reference spectrum;
* exact real-coordinate complex gradients of that reconstruction loss are
  provided for both the mixed spectra (direct path) and the calibration
  spectra (through the closed-form weight map, i.e. implicit
  differentiation of the solve);
* :class:`Endpoint`\\ s keep their spectra locally and only exchange
  fixed-size sufficient statistics (``F x M x M`` covariance sums and
  ``F x M`` adjoint vectors).  With ``F``, ``M`` and the worker count
  fixed, the exchanged cell count is independent of the frame count.

Only the Python standard library is used.
"""
from __future__ import annotations

import cmath
import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from .creation import tensor as _sq_tensor
from .materialize import materialize as _sq_materialize
from .windows import windows as _sq_windows

__all__ = [
    "ComplexTensor",
    "ctensor",
    "as_complex_tensor",
    "csum",
    "cmat_mul",
    "cmat_vec",
    "cmat_hermitian",
    "csolve",
    "cinverse",
    "steering_from_delays",
    "frame_real_channels",
    "analyze_array_recording",
    "analyze_mono_reference",
    "make_scenario",
    "BinFit",
    "BeamModel",
    "learn_weights",
    "beamform",
    "ReconstructionResult",
    "evaluate_reconstruction",
    "SpectrumGradients",
    "spectrum_gradients",
    "train_beamformer",
    "finite_difference_gradient_check",
    "CalStat",
    "MixedStat",
    "Message",
    "CommLog",
    "Endpoint",
    "Partition",
    "partition_endpoints",
    "DistributedResult",
    "run_distributed",
    "communication_report",
]


# ---------------------------------------------------------------------------
# Complex tensor container
# ---------------------------------------------------------------------------

class ComplexTensor:
    """Row-major complex tensor backed by a mutable flat ``list[complex]``."""

    __slots__ = ("shape", "strides", "data")

    def __init__(self, shape: Sequence[int], data: Iterable[complex]):
        shape = tuple(int(s) for s in shape)
        if any(s < 0 for s in shape):
            raise ValueError("tensor dimensions must be nonnegative")
        count = 1
        for size in shape:
            count *= size
        cells = [complex(value) for value in data]
        if len(cells) != count:
            raise ValueError(
                f"value count {len(cells)} does not match shape {shape} ({count})"
            )
        strides: list[int] = []
        step = 1
        for size in reversed(shape):
            strides.append(step)
            step *= size
        self.shape = shape
        self.strides = tuple(reversed(strides))
        self.data = cells

    def address(self, indices: Sequence[int]) -> int:
        if len(indices) != len(self.shape):
            raise IndexError("coordinate rank mismatch")
        offset = 0
        for index, size, stride in zip(indices, self.shape, self.strides):
            if type(index) is not int and not isinstance(index, int):
                raise IndexError("indices must be integers")
            if not -size <= index < size:
                raise IndexError("index out of range")
            offset += (index % size) * stride
        return offset

    def at(self, *indices: int) -> complex:
        return self.data[self.address(indices)]

    def set_at(self, value: complex, *indices: int) -> None:
        self.data[self.address(indices)] = complex(value)

    def values(self) -> tuple[complex, ...]:
        return tuple(self.data)

    def copy(self) -> "ComplexTensor":
        return ComplexTensor(self.shape, list(self.data))

    def map_elements(self, operation: Callable[[complex], complex]) -> "ComplexTensor":
        return ComplexTensor(self.shape, [operation(v) for v in self.data])

    def to_nested(self) -> Any:
        def build(depth: int, offset: int) -> Any:
            if depth == len(self.shape):
                return self.data[offset]
            size = self.shape[depth]
            stride = self.strides[depth]
            return [build(depth + 1, offset + i * stride) for i in range(size)]
        return build(0, 0)

    @classmethod
    def zeros(cls, shape: Sequence[int]) -> "ComplexTensor":
        count = 1
        for size in shape:
            count *= size
        return cls(shape, [0j] * count)

    @classmethod
    def from_nested(cls, nested: Any) -> "ComplexTensor":
        if isinstance(nested, ComplexTensor):
            return nested
        shape: list[int] = []
        node = nested
        while isinstance(node, (list, tuple)):
            shape.append(len(node))
            node = node[0] if len(node) else None
            if node is None:
                break
        flat: list[complex] = []

        def walk(item: Any) -> None:
            if isinstance(item, (list, tuple)):
                for child in item:
                    walk(child)
            else:
                flat.append(complex(item))

        walk(nested)
        if not shape:
            return cls((), [nested])
        return cls(tuple(shape), flat)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"ComplexTensor(shape={self.shape}, values={tuple(round_complex(v) for v in self.data[:8])}{'...' if len(self.data) > 8 else ''})"


def round_complex(z: complex, digits: int = 6) -> complex:
    return complex(round(z.real, digits), round(z.imag, digits))


def ctensor(shape: Sequence[int], values: Iterable[complex]) -> ComplexTensor:
    """Construct a :class:`ComplexTensor` from flat row-major values."""
    return ComplexTensor(shape, values)


def as_complex_tensor(value: Any, shape: Sequence[int] | None = None) -> ComplexTensor:
    """Accept a :class:`ComplexTensor`, nested sequences or flat values."""
    if isinstance(value, ComplexTensor):
        tensor = value
    elif isinstance(value, (list, tuple)) and value and isinstance(value[0], (list, tuple)):
        tensor = ComplexTensor.from_nested(value)
    elif isinstance(value, (list, tuple)) and shape is not None:
        tensor = ComplexTensor(shape, value)
    else:
        tensor = ComplexTensor.from_nested(value)
    if shape is not None and tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"expected shape {tuple(shape)}, got {tensor.shape}")
    return tensor


# ---------------------------------------------------------------------------
# Complex linear-algebra kernel (pure stdlib)
# ---------------------------------------------------------------------------

def csum(items: Iterable[complex]) -> complex:
    """Accurate complex summation using ``math.fsum`` on both parts."""
    reals: list[float] = []
    imags: list[float] = []
    for item in items:
        z = complex(item)
        reals.append(z.real)
        imags.append(z.imag)
    return complex(math.fsum(reals), math.fsum(imags))


def cmat_hermitian(matrix: Sequence[Sequence[complex]]) -> list[list[complex]]:
    """Return ``A^H`` (conjugate transpose)."""
    rows = len(matrix)
    cols = len(matrix[0]) if rows else 0
    return [[complex(matrix[j][i]).conjugate() for j in range(rows)] for i in range(cols)]


def cmat_mul(left: Sequence[Sequence[complex]],
             right: Sequence[Sequence[complex]]) -> list[list[complex]]:
    rows, shared = len(left), len(left[0]) if left else 0
    cols = len(right[0]) if right else 0
    if len(right) != shared:
        raise ValueError("matrix dimension mismatch")
    return [[csum(left[i][k] * right[k][j] for k in range(shared))
             for j in range(cols)] for i in range(rows)]


def cmat_vec(matrix: Sequence[Sequence[complex]],
             vector: Sequence[complex]) -> list[complex]:
    n = len(matrix)
    return [csum(matrix[i][j] * vector[j] for j in range(len(vector))) for i in range(n)]


def cdot_ah(left: Sequence[complex], right: Sequence[complex]) -> complex:
    """``left^H right``."""
    return csum(complex(left[i]).conjugate() * right[i] for i in range(len(left)))


def outer_hermitian_sum(frames: Sequence[Sequence[complex]]) -> list[list[complex]]:
    """``S = sum_t x_t x_t^H`` for a sequence of channel vectors."""
    m = len(frames[0]) if frames else 0
    return [[csum(x[m_i] * x[m_j].conjugate() for x in frames)
             for m_j in range(m)] for m_i in range(m)]


def csolve(matrix: Sequence[Sequence[complex]],
           rhs: Sequence[complex]) -> list[complex]:
    """Solve ``A q = b`` for a complex matrix via Gauss-Jordan with pivoting."""
    n = len(matrix)
    if n == 0 or len(rhs) != n or any(len(row) != n for row in matrix):
        raise ValueError("csolve requires a square matrix and matching rhs")
    aug = [[complex(matrix[i][j]) for j in range(n)] + [complex(rhs[i])]
           for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) <= 1e-14:
            raise ValueError("singular or badly conditioned complex matrix")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        pivot_value = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= pivot_value
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor == 0:
                continue
            for j in range(col, n + 1):
                aug[row][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def cinverse(matrix: Sequence[Sequence[complex]]) -> list[list[complex]]:
    """Inverse of a square complex matrix (via solves against identity)."""
    n = len(matrix)
    identity = [[1.0 + 0j if i == j else 0j for j in range(n)] for i in range(n)]
    columns = [csolve(matrix, [identity[i][j] for i in range(n)]) for j in range(n)]
    return [[columns[j][i] for j in range(n)] for i in range(n)]


# ---------------------------------------------------------------------------
# Steering vectors and time-domain framing / DFT
# ---------------------------------------------------------------------------

def steering_from_delays(delays: Sequence[float], frequencies: Sequence[float]
                         ) -> list[list[complex]]:
    """Unit-modulus steering matrix ``a[f, m] = exp(-2 pi i f_f tau_m)``.

    ``delays`` are per-channel propagation delays (seconds) and ``frequencies``
    are the centre frequencies of the ``F`` bins (Hz).
    """
    return [[cmath.exp(-2j * math.pi * float(f) * float(tau)) for tau in delays]
            for f in frequencies]


def _window_coefficients(width: int, kind: str) -> list[float]:
    if width <= 1:
        return [1.0]
    kind = kind.lower()
    if kind in ("hann", "hanning"):
        return [0.5 * (1.0 - math.cos(2.0 * math.pi * n / (width - 1)))
                for n in range(width)]
    if kind == "hamming":
        return [0.54 - 0.46 * math.cos(2.0 * math.pi * n / (width - 1))
                for n in range(width)]
    if kind in ("rect", "rectangular", "none"):
        return [1.0] * width
    raise ValueError(f"unknown window {kind!r}")


def frame_real_channels(channels: Sequence[Sequence[float]], frame_len: int,
                        hop: int, window: str = "hann"
                        ) -> tuple[list[list[list[float]]], int, tuple[float, ...]]:
    """Frame real multi-channel recordings with the stridequay window view.

    ``channels`` is ``(M, L)``.  The stridequay ``windows`` view carries the
    frame axis with stride ``hop``; materializing it yields logical
    row-major frame samples, exactly as the project's tensor workflow does.

    Returns ``(framed, frame_count, coefficients)`` where ``framed[m][t][n]``
    is the windowed sample.
    """
    if frame_len <= 0 or hop <= 0:
        raise ValueError("frame_len and hop must be positive")
    channels = [list(map(float, channel)) for channel in channels]
    if not channels:
        raise ValueError("at least one channel is required")
    length = len(channels[0])
    if any(len(channel) != length for channel in channels):
        raise ValueError("all channels must share the same length")
    coefficients = tuple(_window_coefficients(frame_len, window))
    framed: list[list[list[float]]] = []
    frame_count: int | None = None
    for channel in channels:
        source = _sq_tensor((length,), channel)
        view = _sq_windows(source, 0, frame_len, step=hop)
        flat = _sq_materialize(view).values()
        count = view.shape[0]
        if frame_count is None:
            frame_count = count
        elif count != frame_count:
            raise ValueError("frame count mismatch across channels")
        blocks = [
            [flat[t * frame_len + n] * coefficients[n] for n in range(frame_len)]
            for t in range(count)
        ]
        framed.append(blocks)
    return framed, int(frame_count or 0), coefficients


def dft_frames(framed_m_t_n: Sequence[Sequence[Sequence[float]]],
               bins: int | None = None) -> ComplexTensor:
    """Naive stdlib DFT of framed channels.

    Input ``(M, T, W)``; output :class:`ComplexTensor` of shape ``(F, T, M)``
    with ``F = bins`` (default ``W // 2 + 1`` one-sided bins).
    """
    m_count = len(framed_m_t_n)
    t_count = len(framed_m_t_n[0]) if m_count else 0
    width = len(framed_m_t_n[0][0]) if t_count else 0
    if bins is None:
        bins = width // 2 + 1
    if bins <= 0 or bins > width:
        raise ValueError("bins must be in [1, frame_len]")
    data: list[complex] = []
    for f in range(bins):
        angle_step = -2.0j * math.pi * f / width
        for t in range(t_count):
            for m in range(m_count):
                frame = framed_m_t_n[m][t]
                spectrum = 0j
                for n, sample in enumerate(frame):
                    if sample:
                        spectrum += sample * cmath.exp(angle_step * n)
                data.append(spectrum)
    return ComplexTensor((bins, t_count, m_count), data)


def analyze_array_recording(channels: Sequence[Sequence[float]], frame_len: int,
                            hop: int, *, window: str = "hann",
                            bins: int | None = None,
                            sample_rate: float = 1.0) -> dict[str, Any]:
    """Full framing + analysis path for an ``(M, L)`` real array recording."""
    framed, frame_count, _ = frame_real_channels(channels, frame_len, hop, window)
    spectra = dft_frames(framed, bins)
    f_count = spectra.shape[0]
    bin_width = frame_len / sample_rate
    freqs = [f * sample_rate / frame_len for f in range(f_count)]
    return {
        "spectra": spectra,
        "frames": frame_count,
        "bins": f_count,
        "channels": len(channels),
        "frame_len": frame_len,
        "hop": hop,
        "window": window,
        "frequencies": freqs,
        "bin_width_hz": sample_rate / frame_len if sample_rate else bin_width,
    }


def analyze_mono_reference(signal: Sequence[float], frame_len: int, hop: int,
                            *, window: str = "hann", bins: int | None = None
                            ) -> ComplexTensor:
    """STFT of a clean mono reference; returns shape ``(F, T)``."""
    analysis = analyze_array_recording([signal], frame_len, hop,
                                       window=window, bins=bins)
    spectra = analysis["spectra"]
    f_count, t_count, _ = spectra.shape
    return ComplexTensor((f_count, t_count),
                         [spectra.at(f, t, 0) for f in range(f_count)
                          for t in range(t_count)])


# ---------------------------------------------------------------------------
# Synthetic deterministic scenario
# ---------------------------------------------------------------------------

def _circular_gaussian(rng: random.Random, power: float) -> complex:
    scale = math.sqrt(max(power, 0.0) / 2.0)
    return complex(rng.gauss(0.0, scale), rng.gauss(0.0, scale))


def make_scenario(*, bins: int = 6, channels: int = 4,
                   cal_frames: int = 32, mix_frames: int = 12,
                   lam: float = 0.3, seed: int = 7,
                   noise_power: float = 0.25, interferer_power: float = 1.0,
                   target_power: float = 1.0,
                   target_phase_slope: float = 0.35,
                   interferer_phase_slope: float = 0.9
                   ) -> dict[str, Any]:
    """Build a deterministic calibration/mixed/reference spectral scenario.

    Calibration frames are noise-only: spatially white sensor noise plus one
    coherent interferer from a second direction.  Mixed frames add the target
    propagating through the specified steering vector; the clean target
    spectrum is the reference.
    """
    rng = random.Random(seed)
    steering = steering_from_delays(
        [(m - (channels - 1) / 2.0) * target_phase_slope / channels
         for m in range(channels)],
        [f / bins for f in range(bins)],
    )
    interference = steering_from_delays(
        [(m - (channels - 1) / 2.0) * interferer_phase_slope / channels
         for m in range(channels)],
        [f / bins for f in range(bins)],
    )

    def noise_frame(f: int) -> list[complex]:
        amplitude = _circular_gaussian(rng, interferer_power)
        return [_circular_gaussian(rng, noise_power)
                + amplitude * interference[f][m] for m in range(channels)]

    cal_data: list[complex] = []
    for f in range(bins):
        for _t in range(cal_frames):
            frame = noise_frame(f)
            for m in range(channels):
                cal_data.append(frame[m])
    calibration = ComplexTensor((bins, cal_frames, channels), cal_data)

    mix_data: list[complex] = []
    ref_data: list[complex] = []
    for f in range(bins):
        for _t in range(mix_frames):
            target = _circular_gaussian(rng, target_power)
            ref_data.append(target)
            noise = noise_frame(f)
            for m in range(channels):
                mix_data.append(steering[f][m] * target + noise[m])
    mixed = ComplexTensor((bins, mix_frames, channels), mix_data)
    reference = ComplexTensor((bins, mix_frames), ref_data)
    steering_tensor = ComplexTensor(
        (bins, channels), [steering[f][m] for f in range(bins)
                           for m in range(channels)])
    return {
        "calibration": calibration,
        "mixed": mixed,
        "reference": reference,
        "steering": steering_tensor,
        "lam": lam,
        "config": {"F": bins, "M": channels, "T_cal": cal_frames,
                   "T_mix": mix_frames, "lambda": lam, "seed": seed},
    }


# ---------------------------------------------------------------------------
# Centralized closed-form learning
# ---------------------------------------------------------------------------

@dataclass
class BinFit:
    """Closed-form solution for one frequency bin."""
    frequency: int
    a: list[complex]                # target steering vector (M,)
    S: list[list[complex]]          # summed calibration outer products (M,M)
    A: list[list[complex]]          # S/N + lambda I
    Q: list[list[complex]]          # A^{-1}
    q: list[complex]                # A^{-1} a
    w: list[complex]                # constrained weights q / d
    denom: float                    # d = a^H Q a, strictly positive real
    n_frames: int                   # N
    lam: float

    @property
    def objective(self) -> float:
        """Minimized value ``w^H A w = 1 / d`` of the stated objective."""
        return 1.0 / self.denom

    def constraint_residual(self) -> float:
        return abs(cdot_ah(self.a, self.w) - 1.0)


def fit_from_statistics(frequency: int,
                        S: Sequence[Sequence[complex]],
                        n_frames: int,
                        a: Sequence[complex],
                        lam: float) -> BinFit:
    """Fit one bin from the additive covariance sum ``S = sum x x^H``."""
    if not isinstance(lam, (int, float)) or isinstance(lam, bool) or lam <= 0:
        raise ValueError("regularization strength lambda must be a positive real")
    n_frames = int(n_frames)
    if n_frames <= 0:
        raise ValueError("at least one calibration frame is required")
    m_count = len(a)
    if m_count == 0 or len(S) != m_count or any(len(row) != m_count for row in S):
        raise ValueError("covariance/steering dimension mismatch")
    lam = float(lam)
    A = [[complex(S[i][j]) / n_frames
          + (lam if i == j else 0.0)
          for j in range(m_count)] for i in range(m_count)]
    Q = cinverse(A)
    q = cmat_vec(Q, a)
    d_complex = cdot_ah(a, q)
    d = d_complex.real
    if d <= 0 or abs(d_complex.imag) > 1e-9 * max(1.0, abs(d)):
        raise ValueError("constraint denominator must be positive real")
    w = [q[m] / d for m in range(m_count)]
    return BinFit(frequency=frequency, a=[complex(v) for v in a],
                  S=[[complex(v) for v in row] for row in S], A=A, Q=Q,
                  q=q, w=w, denom=d, n_frames=n_frames, lam=lam)


@dataclass
class BeamModel:
    """All per-bin learned weights and the solver state needed for gradients."""
    weights: ComplexTensor          # (F, M)
    steering: ComplexTensor         # (F, M)
    fits: list[BinFit]
    calibration: ComplexTensor | None = None

    @property
    def bins(self) -> int:
        return self.weights.shape[0]

    @property
    def channels(self) -> int:
        return self.weights.shape[1]

    @property
    def calibration_loss_per_bin(self) -> list[float]:
        return [fit.objective for fit in self.fits]

    @property
    def calibration_loss(self) -> float:
        """Mean over bins of the minimized calibration objective."""
        return math.fsum(fit.objective for fit in self.fits) / len(self.fits)

    def constraint_residual(self) -> float:
        worst = 0.0
        for f, fit in enumerate(self.fits):
            worst = max(worst, fit.constraint_residual())
        return worst


def _normalize_steering(steering: Any, f_count: int, m_count: int) -> ComplexTensor:
    if isinstance(steering, ComplexTensor):
        st = steering
    elif isinstance(steering, (list, tuple)) and steering and isinstance(steering[0], (list, tuple)):
        st = ComplexTensor.from_nested(steering)
    else:
        st = ComplexTensor.from_nested(steering)
    if st.shape == (m_count,):
        return ComplexTensor((f_count, m_count),
                             [st.at(m) for _f in range(f_count) for m in range(m_count)])
    if st.shape != (f_count, m_count):
        raise ValueError(
            f"steering must have shape ({f_count},{m_count}) or ({m_count},), got {st.shape}")
    return st


def learn_weights(calibration: Any, steering: Any, lam: float) -> BeamModel:
    """Learn the per-bin complex weight vectors from all calibration frames.

    ``calibration`` has shape ``(F, T_c, M)`` and ``steering`` either
    ``(F, M)`` or a single ``(M,)`` vector shared by every bin.
    """
    cal = as_complex_tensor(calibration)
    if len(cal.shape) != 3:
        raise ValueError(f"calibration spectra must be rank 3 (F,T,M), got {cal.shape}")
    f_count, n_cal, m_count = cal.shape
    if f_count == 0 or n_cal == 0 or m_count == 0:
        raise ValueError("F, T_c and M must all be positive")
    st = _normalize_steering(steering, f_count, m_count)
    fits: list[BinFit] = []
    weight_data: list[complex] = []
    for f in range(f_count):
        frames = [[cal.at(f, t, m) for m in range(m_count)] for t in range(n_cal)]
        a_f = [st.at(f, m) for m in range(m_count)]
        S = outer_hermitian_sum(frames)
        fit = fit_from_statistics(f, S, n_cal, a_f, lam)
        fits.append(fit)
        weight_data.extend(fit.w)
    return BeamModel(weights=ComplexTensor((f_count, m_count), weight_data),
                     steering=st, fits=fits, calibration=cal)


# ---------------------------------------------------------------------------
# Forward enhancement and reconstruction metric
# ---------------------------------------------------------------------------

def beamform(weights: Any, spectra: Any) -> ComplexTensor:
    """Apply per-bin weights: ``y[f,t] = w[f]^H x[f,t]`` -> shape ``(F,T)``."""
    w = as_complex_tensor(weights)
    x = as_complex_tensor(spectra)
    if len(x.shape) != 3:
        raise ValueError(f"spectra must be rank 3 (F,T,M), got {x.shape}")
    f_count, t_count, m_count = x.shape
    if w.shape != (f_count, m_count):
        raise ValueError(f"weights shape {w.shape} incompatible with spectra "
                         f"({f_count},{t_count},{m_count})")
    data: list[complex] = []
    for f in range(f_count):
        for t in range(t_count):
            data.append(csum(w.at(f, m).conjugate() * x.at(f, t, m)
                             for m in range(m_count)))
    return ComplexTensor((f_count, t_count), data)


@dataclass
class ReconstructionResult:
    outputs: ComplexTensor          # (F, T_m)
    errors: ComplexTensor           # (F, T_m) = output - clean reference
    mse: float                      # mean |error|^2 over all F*T_m cells
    mse_per_bin: list[float]


def evaluate_reconstruction(weights: Any, mixed: Any, reference: Any
                            ) -> ReconstructionResult:
    """Beamform mixed frames and measure complex reconstruction error."""
    w = as_complex_tensor(weights)
    x = as_complex_tensor(mixed)
    ref = as_complex_tensor(reference)
    if len(x.shape) != 3:
        raise ValueError("mixed spectra must have shape (F,T,M)")
    f_count, t_mix, m_count = x.shape
    if ref.shape != (f_count, t_mix):
        raise ValueError(f"reference must have shape ({f_count},{t_mix}), got {ref.shape}")
    outputs = beamform(w, x)
    errors = ComplexTensor(
        (f_count, t_mix),
        [outputs.at(f, t) - ref.at(f, t)
         for f in range(f_count) for t in range(t_mix)])
    per_bin: list[float] = []
    total_energy = 0.0
    for f in range(f_count):
        energy = math.fsum(abs(errors.at(f, t)) ** 2 for t in range(t_mix))
        per_bin.append(energy / t_mix if t_mix else 0.0)
        total_energy += energy
    mse = total_energy / (f_count * t_mix) if f_count * t_mix else 0.0
    return ReconstructionResult(outputs=outputs, errors=errors, mse=mse,
                                mse_per_bin=per_bin)


# ---------------------------------------------------------------------------
# Exact gradients of the reconstruction loss
#
# Convention: a gradient array G for complex input Z is the real-coordinate
# gradient G = dL/d(Re Z) + i dL/d(Im Z), so that
#     dL = sum Re( conj(G) dZ )
# which is the convention finite differences of real/imaginary perturbations
# and common autodiff engines report.
# ---------------------------------------------------------------------------

def _mixed_downstream_gradient(fit_weight_block, mixed_block, error_vector, c):
    """``G_w[m] = 2 c sum_t X_m[t,m] conj(E[t])`` for one bin."""
    t_count = len(error_vector)
    m_count = len(fit_weight_block)
    return [2.0 * c * csum(mixed_block[t][m] * error_vector[t].conjugate()
                           for t in range(t_count))
            for m in range(m_count)]


def _adjoint_h(fit: BinFit, g_w: Sequence[complex]) -> list[complex]:
    """Adjoint vector propagating the reconstruction gradient through the solve.

    ``h = -Q g + d Re(g^H w) w``  with ``Q = A^{-1}`` and ``d = a^H Q a``.
    """
    p = cmat_vec(fit.Q, g_w)
    kappa_real = cdot_ah(g_w, fit.w).real
    return [-p[m] + fit.denom * kappa_real * fit.w[m]
            for m in range(len(fit.w))]


def calibration_gradient_block(w: Sequence[complex],
                               h: Sequence[complex],
                               frames: Sequence[Sequence[complex]],
                               n_frames: int) -> list[list[complex]]:
    """Gradient of the reconstruction loss wrt one bin's calibration frames.

    For frame ``t`` with channel vector ``x``::

        y = x^H w, b = h^H x
        G[t,m] = (conj(y) h[m] + b w[m]) / N
    """
    result: list[list[complex]] = []
    for x in frames:
        y = cdot_ah(x, w)          # x^H w
        b = cdot_ah(h, x)          # h^H x
        result.append([(y.conjugate() * h[m] + b * w[m]) / n_frames
                       for m in range(len(w))])
    return result


def calibration_objective_gradient_block(w: Sequence[complex],
                                          frames: Sequence[Sequence[complex]],
                                          n_frames: int,
                                          bins: int) -> list[list[complex]]:
    """Gradient of ``mean_f J_f*`` wrt one bin's calibration spectra.

    ``G[t,m] = 2 conj(y_t) w[m] / (F N)`` with ``y_t = x_t^H w``.
    """
    scale = 2.0 / (bins * n_frames)
    result = []
    for x in frames:
        y = cdot_ah(x, w)
        result.append([scale * y.conjugate() * w[m] for m in range(len(w))])
    return result


def mixed_gradient_block(w: Sequence[complex],
                         errors: Sequence[complex],
                         c: float) -> list[list[complex]]:
    """Gradient of the mean reconstruction loss wrt one bin's mixed spectra.

    ``G[t,m] = 2 c E[t] w[m]``.
    """
    return [[2.0 * c * errors[t] * w[m] for m in range(len(w))]
            for t in range(len(errors))]


@dataclass
class SpectrumGradients:
    loss: float                                  # reconstruction MSE
    grad_mixed: ComplexTensor                    # (F,T_m,M)
    grad_calibration: ComplexTensor              # (F,T_c,M)
    grad_weights: ComplexTensor                  # (F,M), G_w downstream
    adjoint_h: ComplexTensor                     # (F,M)
    grad_calibration_objective: ComplexTensor    # (F,T_c,M)


def spectrum_gradients(model: BeamModel, mixed: Any, reference: Any
                       ) -> SpectrumGradients:
    """Exact gradients of the reconstruction MSE for both spectrum batches.

    The calibration gradient differentiates the whole closed-form weight
    learning map ``X_cal -> S -> A -> Q -> w`` (implicit differentiation).
    """
    xm = as_complex_tensor(mixed)
    ref = as_complex_tensor(reference)
    f_count, t_mix, m_count = xm.shape
    if model.bins != f_count or model.channels != m_count:
        raise ValueError("model dimensions do not match mixed spectra")
    recon = evaluate_reconstruction(model.weights, xm, ref)
    c = 1.0 / (f_count * t_mix)

    gw_data: list[complex] = []
    h_data: list[complex] = []
    cal_grad_data: list[complex] = []
    cal_obj_grad_data: list[complex] = []
    mix_grad_data: list[complex] = []

    cal = model.calibration
    if cal is None:
        raise ValueError("BeamModel was not fitted from a full calibration tensor; "
                         "use the distributed endpoint path for local gradients")
    t_cal = cal.shape[1]

    for f in range(f_count):
        fit = model.fits[f]
        w_f = [model.weights.at(f, m) for m in range(m_count)]
        xm_f = [[xm.at(f, t, m) for m in range(m_count)] for t in range(t_mix)]
        e_f = [recon.errors.at(f, t) for t in range(t_mix)]

        g_w = _mixed_downstream_gradient(w_f, xm_f, e_f, c)
        gw_data.extend(g_w)
        h_f = _adjoint_h(fit, g_w)
        h_data.extend(h_f)

        cal_frames = [[cal.at(f, t, m) for m in range(m_count)]
                      for t in range(t_cal)]
        cal_block = calibration_gradient_block(w_f, h_f, cal_frames, fit.n_frames)
        cal_obj_block = calibration_objective_gradient_block(
            w_f, cal_frames, fit.n_frames, f_count)
        for t in range(t_cal):
            cal_grad_data.extend(cal_block[t])
            cal_obj_grad_data.extend(cal_obj_block[t])

        mix_block = mixed_gradient_block(w_f, e_f, c)
        for t in range(t_mix):
            mix_grad_data.extend(mix_block[t])

    return SpectrumGradients(
        loss=recon.mse,
        grad_mixed=ComplexTensor((f_count, t_mix, m_count), mix_grad_data),
        grad_calibration=ComplexTensor((f_count, t_cal, m_count), cal_grad_data),
        grad_weights=ComplexTensor((f_count, m_count), gw_data),
        adjoint_h=ComplexTensor((f_count, m_count), h_data),
        grad_calibration_objective=ComplexTensor(
            (f_count, t_cal, m_count), cal_obj_grad_data),
    )


@dataclass
class TrainingResult:
    model: BeamModel
    reconstruction: ReconstructionResult
    gradients: SpectrumGradients


def train_beamformer(calibration: Any, steering: Any, lam: float,
                     mixed: Any | None = None,
                     reference: Any | None = None) -> BeamModel | TrainingResult:
    """Fit weights; when mixed + reference are given, also evaluate and gradient."""
    model = learn_weights(calibration, steering, lam)
    if mixed is None or reference is None:
        return model
    recon = evaluate_reconstruction(model.weights, mixed, reference)
    grads = spectrum_gradients(model, mixed, reference)
    return TrainingResult(model=model, reconstruction=recon, gradients=grads)


def finite_difference_gradient_check(model: BeamModel, mixed: Any, reference: Any,
                                     *, epsilon: float = 1e-6,
                                     max_elements: int | None = None,
                                     seed: int = 0) -> dict[str, float]:
    """Compare analytic spectrum gradients against central finite differences.

    Returns max absolute real/imag coordinate error for the mixed and
    calibration gradients of the reconstruction loss.  The calibration check
    refits the closed-form weights for every perturbed element, so it exercises
    the implicit differentiation through the solver.
    """
    xm0 = as_complex_tensor(mixed)
    ref = as_complex_tensor(reference)
    cal0 = model.calibration
    if cal0 is None:
        raise ValueError("finite-difference check needs the calibration tensor")
    grads = spectrum_gradients(model, xm0, ref)
    rng = random.Random(seed)

    def loss_with(cal: ComplexTensor | None, mix: ComplexTensor | None) -> float:
        if cal is not None:
            m = learn_weights(cal, model.steering, model.fits[0].lam)
        else:
            m = model
        x_use = xm0 if mix is None else mix
        return evaluate_reconstruction(m.weights, x_use, ref).mse

    def coordinate_error(tensor: ComplexTensor, grad: ComplexTensor,
                         which: str, count: int) -> float:
        indices = list(range(len(tensor.data)))
        if max_elements is not None and len(indices) > max_elements:
            rng.shuffle(indices)
            indices = indices[:max_elements]
        worst = 0.0
        for idx in indices:
            for part in ("real", "imag"):
                base = tensor.data[idx]
                h = epsilon
                up = list(tensor.data)
                down = list(tensor.data)
                if part == "real":
                    up[idx] = base + h
                    down[idx] = base - h
                else:
                    up[idx] = base + 1j * h
                    down[idx] = base - 1j * h
                t_up = ComplexTensor(tensor.shape, up)
                t_down = ComplexTensor(tensor.shape, down)
                if which == "cal":
                    l_up = loss_with(t_up, None)
                    l_down = loss_with(t_down, None)
                    g = grad.data[idx]
                else:
                    l_up = loss_with(None, t_up)
                    l_down = loss_with(None, t_down)
                    g = grad.data[idx]
                fd = (l_up - l_down) / (2.0 * h)
                analytic = g.real if part == "real" else g.imag
                worst = max(worst, abs(fd - analytic))
        return worst

    return {
        "grad_mixed_fd_max_abs_error": coordinate_error(
            xm0, grads.grad_mixed, "mix", max_elements or len(xm0.data)),
        "grad_calibration_fd_max_abs_error": coordinate_error(
            cal0, grads.grad_calibration, "cal", max_elements or len(cal0.data)),
        "epsilon": epsilon,
    }


# ---------------------------------------------------------------------------
# Distributed endpoints, fixed-size messages and protocol
# ---------------------------------------------------------------------------

@dataclass
class Message:
    phase: str
    direction: str                 # "upstream" or "broadcast"
    endpoint: int | str
    kind: str
    shape: tuple[int, ...]
    complex_cells: int = 0
    real_cells: int = 0

    @property
    def scalar_cells(self) -> int:
        """Cells on the wire; one complex number counts as two real scalars."""
        return 2 * self.complex_cells + self.real_cells

    @property
    def wire_bytes(self) -> int:
        return 16 * self.complex_cells + 8 * self.real_cells


class CommLog:
    """Records exchanged messages and proves frame-count-independent volume."""

    def __init__(self) -> None:
        self.messages: list[Message] = []

    def record(self, phase: str, direction: str, endpoint: int | str,
               kind: str, shape: Sequence[int], *,
               complex_cells: int | None = None, real_cells: int = 0) -> Message:
        shape = tuple(shape)
        if complex_cells is None:
            complex_cells = 1
            for size in shape:
                complex_cells *= size
        message = Message(phase, direction, endpoint, kind, shape,
                          complex_cells, real_cells)
        self.messages.append(message)
        return message

    def scalar_cells(self) -> int:
        return sum(m.scalar_cells for m in self.messages)

    def wire_bytes(self) -> int:
        return sum(m.wire_bytes for m in self.messages)

    def payload_kinds(self) -> list[tuple[str, tuple[int, ...]]]:
        return [(m.kind, m.shape) for m in self.messages]

    def report(self) -> dict[str, Any]:
        by_phase: dict[str, int] = {}
        for message in self.messages:
            by_phase[message.phase] = by_phase.get(message.phase, 0) + message.scalar_cells
        return {
            "messages": len(self.messages),
            "scalar_cells": self.scalar_cells(),
            "wire_bytes_assuming_complex128": self.wire_bytes(),
            "scalar_cells_by_phase": by_phase,
            "payloads": [{"phase": m.phase, "direction": m.direction,
                          "endpoint": m.endpoint, "kind": m.kind,
                          "shape": list(m.shape), "scalar_cells": m.scalar_cells}
                         for m in self.messages],
        }


@dataclass
class CalStat:
    endpoint: int
    n_cal: int
    S: list[list[list[complex]]]     # (F, M, M)
    indices: tuple[int, ...] = ()


@dataclass
class MixedStat:
    endpoint: int
    n_mix: int
    energy: float                     # sum_f,t |E|^2
    energy_per_bin: list[float]      # (F,)
    gw: list[list[complex]]          # (F, M) unnormalized sum X conj(E)
    indices: tuple[int, ...] = ()


class Endpoint:
    """A working end that keeps its own spectral frames and never uploads them."""

    def __init__(self, endpoint_id: int, *,
                 calibration: Any = None, mixed: Any = None,
                 reference: Any = None,
                 cal_indices: Sequence[int] = (),
                 mix_indices: Sequence[int] = ()):
        self.eid = int(endpoint_id)
        self.calibration = (as_complex_tensor(calibration)
                            if calibration is not None else None)
        self.mixed = as_complex_tensor(mixed) if mixed is not None else None
        self.reference = as_complex_tensor(reference) if reference is not None else None
        self.cal_indices = tuple(int(i) for i in cal_indices)
        self.mix_indices = tuple(int(i) for i in mix_indices)
        if (self.mixed is None) != (self.reference is None):
            raise ValueError("mixed spectra and clean reference must be provided together")
        if self.calibration is not None and len(self.calibration.shape) != 3:
            raise ValueError("endpoint calibration must be (F,T,M)")
        if self.mixed is not None and len(self.mixed.shape) != 3:
            raise ValueError("endpoint mixed spectra must be (F,T,M)")

    def calibration_statistic(self) -> CalStat | None:
        if self.calibration is None:
            return None
        cal = self.calibration
        f_count, t_local, m_count = cal.shape
        s_all: list[list[list[complex]]] = []
        for f in range(f_count):
            frames = [[cal.at(f, t, m) for m in range(m_count)]
                      for t in range(t_local)]
            s_all.append(outer_hermitian_sum(frames))
        return CalStat(self.eid, t_local, s_all, self.cal_indices)

    def mixed_statistic(self, weights: ComplexTensor) -> MixedStat | None:
        if self.mixed is None or self.reference is None:
            return None
        xm = self.mixed
        ref = self.reference
        f_count, t_local, m_count = xm.shape
        if ref.shape != (f_count, t_local):
            raise ValueError("endpoint reference shape mismatch")
        outputs = beamform(weights, xm)
        energy_per_bin: list[float] = []
        gw: list[list[complex]] = []
        total_energy = 0.0
        for f in range(f_count):
            errors = [outputs.at(f, t) - ref.at(f, t) for t in range(t_local)]
            energy_f = math.fsum(abs(e) ** 2 for e in errors)
            energy_per_bin.append(energy_f)
            total_energy += energy_f
            gw.append([csum(xm.at(f, t, m) * errors[t].conjugate()
                            for t in range(t_local)) for m in range(m_count)])
        return MixedStat(self.eid, t_local, total_energy, energy_per_bin, gw,
                         self.mix_indices)

    def local_calibration_gradients(self, weights: ComplexTensor,
                                    adjoint_h: ComplexTensor,
                                    global_n_cal: int) -> ComplexTensor | None:
        if self.calibration is None:
            return None
        cal = self.calibration
        f_count, t_local, m_count = cal.shape
        data: list[complex] = []
        for f in range(f_count):
            w_f = [weights.at(f, m) for m in range(m_count)]
            h_f = [adjoint_h.at(f, m) for m in range(m_count)]
            frames = [[cal.at(f, t, m) for m in range(m_count)]
                      for t in range(t_local)]
            block = calibration_gradient_block(w_f, h_f, frames, global_n_cal)
            for t in range(t_local):
                data.extend(block[t])
        return ComplexTensor((f_count, t_local, m_count), data)

    def local_mixed_gradients(self, weights: ComplexTensor,
                              normalization: float) -> ComplexTensor | None:
        if self.mixed is None or self.reference is None:
            return None
        xm = self.mixed
        ref = self.reference
        f_count, t_local, m_count = xm.shape
        outputs = beamform(weights, xm)
        data: list[complex] = []
        for f in range(f_count):
            errors = [outputs.at(f, t) - ref.at(f, t) for t in range(t_local)]
            w_f = [weights.at(f, m) for m in range(m_count)]
            block = mixed_gradient_block(w_f, errors, normalization)
            for t in range(t_local):
                data.extend(block[t])
        return ComplexTensor((f_count, t_local, m_count), data)


class Partition:
    """Frame-to-endpoint assignment produced by :func:`partition_endpoints`."""

    def __init__(self, endpoints: list[Endpoint],
                 cal_groups: list[tuple[int, ...]],
                 mix_groups: list[tuple[int, ...]],
                 mode: str):
        self.endpoints = endpoints
        self.cal_groups = cal_groups
        self.mix_groups = mix_groups
        self.mode = mode


def _index_groups(total: int, k_workers: int, mode: str,
                 rng: random.Random) -> list[tuple[int, ...]]:
    if k_workers <= 0:
        raise ValueError("worker count must be positive")
    if mode == "contiguous":
        return [tuple(range(i * total // k_workers, (i + 1) * total // k_workers))
                for i in range(k_workers)]
    if mode == "interleaved":
        return [tuple(range(k, total, k_workers)) for k in range(k_workers)]
    if mode == "random":
        permutation = list(range(total))
        rng.shuffle(permutation)
        return [tuple(permutation[i * total // k_workers:(i + 1) * total // k_workers])
                for i in range(k_workers)]
    raise ValueError(f"unknown partition mode {mode!r}")


def _slice_frames(tensor: ComplexTensor, indices: Sequence[int]) -> ComplexTensor:
    f_count, _t, m_count = tensor.shape
    return ComplexTensor(
        (f_count, len(indices), m_count),
        [tensor.at(f, t, m) for f in range(f_count) for t in indices
         for m in range(m_count)])


def _slice_frames_2d(tensor: ComplexTensor, indices: Sequence[int]) -> ComplexTensor:
    f_count, _t = tensor.shape
    return ComplexTensor((f_count, len(indices)),
                         [tensor.at(f, t) for f in range(f_count) for t in indices])


def partition_endpoints(calibration: Any, mixed: Any | None, reference: Any | None,
                        k_workers: int, *, mode: str = "contiguous",
                        seed: int = 1234) -> Partition:
    """Place framed spectra on ``K`` endpoints without copying full batches out.

    ``mode`` is ``"contiguous"``, ``"interleaved"`` or ``"random"``.  The same
    frame collection under any partition must reproduce the centralized loss
    and per-frame local gradients after aggregation.
    """
    cal = as_complex_tensor(calibration)
    if len(cal.shape) != 3:
        raise ValueError("calibration must be (F,T,M)")
    t_cal = cal.shape[1]
    rng_cal = random.Random(seed)
    cal_groups = _index_groups(t_cal, k_workers, mode, rng_cal)
    mix_groups: list[tuple[int, ...]] = []
    endpoints: list[Endpoint] = []
    mix_ct = as_complex_tensor(mixed) if mixed is not None else None
    ref_ct = as_complex_tensor(reference) if reference is not None else None
    if (mix_ct is None) != (ref_ct is None):
        raise ValueError("mixed and reference must both be given or both omitted")
    if mix_ct is not None:
        if len(mix_ct.shape) != 3 or mix_ct.shape[0] != cal.shape[0] \
                or mix_ct.shape[2] != cal.shape[2]:
            raise ValueError("mixed dimensions must match F and M of calibration")
        if ref_ct.shape != (mix_ct.shape[0], mix_ct.shape[1]):
            raise ValueError("reference shape must be (F,T_mix)")
        t_mix = mix_ct.shape[1]
        rng_mix = random.Random(seed + 1)
        mix_groups = _index_groups(t_mix, k_workers, mode, rng_mix)
    for k in range(k_workers):
        ep_cal = _slice_frames(cal, cal_groups[k])
        ep_mix = _slice_frames(mix_ct, mix_groups[k]) if mix_ct is not None else None
        ep_ref = _slice_frames_2d(ref_ct, mix_groups[k]) if ref_ct is not None else None
        endpoints.append(Endpoint(
            k, calibration=ep_cal, mixed=ep_mix, reference=ep_ref,
            cal_indices=cal_groups[k], mix_indices=mix_groups[k]))
    return Partition(endpoints, cal_groups, mix_groups, mode)


@dataclass
class LocalGradientBundle:
    endpoint: int
    cal_grad: ComplexTensor | None
    mix_grad: ComplexTensor | None
    cal_indices: tuple[int, ...]
    mix_indices: tuple[int, ...]


@dataclass
class DistributedResult:
    model: BeamModel
    mse: float
    mse_per_bin: list[float]
    grad_weights: ComplexTensor
    adjoint_h: ComplexTensor
    local_bundles: list[LocalGradientBundle]
    grad_calibration: ComplexTensor | None     # assembled in global frame order
    grad_mixed: ComplexTensor | None
    comm: CommLog
    k_workers: int

    def local_gradients(self) -> list[LocalGradientBundle]:
        return self.local_bundles


def assemble_frame_gradients(bundles: Sequence[LocalGradientBundle],
                             total_frames: int, shape_prefix: Sequence[int],
                             kind: str) -> ComplexTensor:
    """Place per-endpoint local gradient blocks back into global frame order."""
    prefix = tuple(shape_prefix)               # (F,)
    if kind == "cal":
        first = next((b.cal_grad for b in bundles if b.cal_grad is not None), None)
        indices_list = [b.cal_indices for b in bundles]
    else:
        first = next((b.mix_grad for b in bundles if b.mix_grad is not None), None)
        indices_list = [b.mix_indices for b in bundles]
    if first is None:
        raise ValueError("no local gradients to assemble")
    f_count = first.shape[0]
    m_count = first.shape[2] if len(first.shape) == 3 else None
    if m_count is None:
        raise ValueError("expected rank-3 frame gradients")
    assembled = ComplexTensor.zeros((f_count, total_frames, m_count))
    for bundle, indices in zip(bundles, indices_list):
        block = bundle.cal_grad if kind == "cal" else bundle.mix_grad
        if block is None:
            continue
        for local_t, global_t in enumerate(indices):
            for f in range(f_count):
                for m in range(m_count):
                    assembled.set_at(block.at(f, local_t, m), f, global_t, m)
    return assembled


def run_distributed(endpoints: Sequence[Endpoint], steering: Any, lam: float,
                    *, comm: CommLog | None = None,
                    assemble: bool = True) -> DistributedResult:
    """Run the fixed-size-statistics protocol over local endpoints.

    Phase 1 -- each end uploads ``S_k`` ``(F,M,M)`` and its cal frame count;
    the coordinator forms the global constrained-ridge weights.
    Phase 2 -- weights are broadcast; each mixed end returns the fixed-size
    unnormalized downstream vector ``sum X conj(E)`` plus its error energy.
    Phase 3 -- the coordinator returns the adjoint ``h`` ``(F,M)`` and global
    normalization counts.
    Phase 4 -- every end computes the gradients for its own spectra locally.
    """
    if not endpoints:
        raise ValueError("at least one endpoint is required")
    comm = comm or CommLog()
    st = as_complex_tensor(steering)
    # Infer F, M from steering (accept shared (M,) steering).
    sample_cal = next((ep.calibration for ep in endpoints
                       if ep.calibration is not None), None)
    sample_mix = next((ep.mixed for ep in endpoints if ep.mixed is not None), None)
    if sample_cal is not None:
        f_count, _tc, m_count = sample_cal.shape
    elif sample_mix is not None:
        f_count, _tm, m_count = sample_mix.shape
    else:
        raise ValueError("endpoints hold no spectra")
    st_global = _normalize_steering(st, f_count, m_count)

    # ---- Phase 1: calibration sufficient statistics ---------------------
    cal_stats: list[CalStat] = []
    global_n_cal = 0
    s_global: list[list[list[complex]]] = [
        [[0j for _m in range(m_count)] for _n in range(m_count)]
        for _f in range(f_count)]
    for ep in endpoints:
        stat = ep.calibration_statistic()
        if stat is None:
            continue
        comm.record("calibration_stat", "upstream", ep.eid, "cal_covariance_sum",
                    (f_count, m_count, m_count))
        comm.record("calibration_stat", "upstream", ep.eid, "cal_frame_count",
                    (1,), complex_cells=0, real_cells=1)
        cal_stats.append(stat)
        global_n_cal += stat.n_cal
        for f in range(f_count):
            for i in range(m_count):
                for j in range(m_count):
                    s_global[f][i][j] = csum(
                        [s_global[f][i][j]] + [stat.S[f][i][j]])
    if global_n_cal == 0:
        raise ValueError("no calibration frames across endpoints")

    fits: list[BinFit] = []
    weight_data: list[complex] = []
    for f in range(f_count):
        a_f = [st_global.at(f, m) for m in range(m_count)]
        fit = fit_from_statistics(f, s_global[f], global_n_cal, a_f, lam)
        fits.append(fit)
        weight_data.extend(fit.w)
    weights = ComplexTensor((f_count, m_count), weight_data)
    model = BeamModel(weights=weights, steering=st_global, fits=fits,
                      calibration=None)

    for ep in endpoints:
        comm.record("weight_broadcast", "broadcast", ep.eid, "beam_weights",
                    (f_count, m_count))
        comm.record("protocol_scalars", "broadcast", ep.eid,
                    "global_cal_frame_count", (1,), complex_cells=0, real_cells=1)

    # ---- Phase 2: mixed reconstruction statistics -----------------------
    mix_stats: list[MixedStat] = []
    total_energy = 0.0
    energy_per_bin = [0.0] * f_count
    global_n_mix = 0
    gw_global: list[list[complex]] = [
        [0j for _m in range(m_count)] for _f in range(f_count)]
    for ep in endpoints:
        stat = ep.mixed_statistic(weights)
        if stat is None:
            continue
        comm.record("mixed_stat", "upstream", ep.eid, "mixed_downstream_sum",
                    (f_count, m_count))
        comm.record("mixed_stat", "upstream", ep.eid, "mixed_error_energy",
                    (f_count,), complex_cells=0, real_cells=f_count + 1)
        mix_stats.append(stat)
        global_n_mix += stat.n_mix
        total_energy += stat.energy
        for f in range(f_count):
            energy_per_bin[f] += stat.energy_per_bin[f]
            for m in range(m_count):
                gw_global[f][m] = csum([gw_global[f][m], stat.gw[f][m]])
    if global_n_mix == 0:
        raise ValueError("no mixed frames with references across endpoints")

    normalization = 1.0 / (f_count * global_n_mix)
    mse = total_energy / (f_count * global_n_mix)
    mse_per_bin = [energy_per_bin[f] / global_n_mix for f in range(f_count)]
    g_w = ComplexTensor(
        (f_count, m_count),
        [2.0 * normalization * gw_global[f][m]
         for f in range(f_count) for m in range(m_count)])

    # ---- Phase 3: adjoint h and normalization broadcast ------------------
    h_data: list[complex] = []
    for f in range(f_count):
        g_f = [g_w.at(f, m) for m in range(m_count)]
        h_data.extend(_adjoint_h(fits[f], g_f))
    adjoint_h = ComplexTensor((f_count, m_count), h_data)
    for ep in endpoints:
        comm.record("adjoint_broadcast", "broadcast", ep.eid, "adjoint_h",
                    (f_count, m_count))
        comm.record("protocol_scalars", "broadcast", ep.eid,
                    "global_mix_frame_count", (1,), complex_cells=0, real_cells=1)

    # ---- Phase 4: local gradients stay at the owning endpoint -----------
    bundles: list[LocalGradientBundle] = []
    for ep in endpoints:
        cal_grad = ep.local_calibration_gradients(
            weights, adjoint_h, global_n_cal) if ep.calibration is not None else None
        mix_grad = ep.local_mixed_gradients(
            weights, normalization) if ep.mixed is not None else None
        bundles.append(LocalGradientBundle(
            endpoint=ep.eid, cal_grad=cal_grad, mix_grad=mix_grad,
            cal_indices=ep.cal_indices, mix_indices=ep.mix_indices))

    grad_cal = grad_mix = None
    if assemble:
        if all(b.cal_grad is None or len(b.cal_indices) == b.cal_grad.shape[1]
               for b in bundles) and any(b.cal_grad is not None for b in bundles):
            grad_cal = assemble_frame_gradients(
                bundles, global_n_cal, (f_count,), "cal")
        if any(b.mix_grad is not None for b in bundles):
            grad_mix = assemble_frame_gradients(
                bundles, global_n_mix, (f_count,), "mix")

    return DistributedResult(
        model=model, mse=mse, mse_per_bin=mse_per_bin, grad_weights=g_w,
        adjoint_h=adjoint_h, local_bundles=bundles,
        grad_calibration=grad_cal, grad_mixed=grad_mix, comm=comm,
        k_workers=len(endpoints))


def communication_report(result: DistributedResult) -> dict[str, Any]:
    return result.comm.report()
