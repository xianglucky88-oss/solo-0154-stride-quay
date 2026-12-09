"""Sparse dictionary coding, held-out reconstruction loss and dictionary gradients.

The model uses a feature-indexed dictionary ``D`` of shape ``(F, K)``: row
``D[f]`` is the atom-coefficient vector that reconstructs feature ``f`` from a
shared code vector ``c_n`` of shape ``(K,)`` for sample ``n``::

    X[n, f] ~= sum_k C[n, k] * D[f, k].

For every sample the shared code is determined from the *encoding* features
only by the elastic-net objective

    min_c  sum_{f in E} (X[n, f] - D[f] . c)^2
           + l1 * sum_k |c_k| + l2 * sum_k c_k^2

with given positive strengths ``l1`` and ``l2``.  The dictionary is trained
with the mean squared reconstruction error over the batch's *held-out*
features ``H``::

    loss = 1 / (N * |H|) * sum_{n, f in H} (X[n, f] - D[f] . C[n])^2

and the exact dictionary gradient (codes held at their coding solution) is

    d loss / d D[f, k] = -2 / (N * |H|) * sum_n R[n, f] * C[n, k],  f in H.

The :class:`SparseEnd` / :func:`distributed_sparse` layer keeps each feature
shard together with its dictionary rows at one end.  An end may independently
permute its sample rows and its local feature order; the routed gradients are
always aligned row-for-row with the end's own dictionary tensor, and the
aggregated loss and canonical gradients equal centralized training.

Only the Python standard library and the in-process :class:`~stridequay.Tensor`
runtime are used; no BLAS or device kernels.
"""

from dataclasses import dataclass
from math import fsum

from .creation import tensor
from .view import Tensor

__all__ = (
    'SparseDictionaryResult',
    'TrainingResult',
    'SparseDictionaryModel',
    'SparseDictionary',
    'SparseEnd',
    'End',
    'FeatureEnd',
    'Endpoint',
    'Shard',
    'Worker',
    'Node',
    'Client',
    'Party',
    'Device',
    'DistributedSparseResult',
    'as_matrix',
    'elastic_net_coefficients',
    'elastic_net',
    'solve_elastic_net',
    'elastic_net_codes',
    'sparse_codes',
    'sparse_encode',
    'compute_sparse_codes',
    'encode_samples',
    'solve_sparse_codes',
    'heldout_residuals',
    'heldout_loss',
    'held_out_loss',
    'holdout_loss',
    'held_out_mse',
    'mean_squared_reconstruction_error',
    'reconstruction_mse',
    'dictionary_gradient',
    'dictionary_gradients',
    'dict_gradient',
    'sparse_dictionary',
    'evaluate_sparse_dictionary',
    'dictionary_gradient_step',
    'train_sparse_dictionary',
    'fit_sparse_dictionary',
    'distributed_sparse',
    'distributed_sparse_dictionary',
    'evaluate_ends',
    'sparse_dictionary_ends',
    'distributed_evaluation',
    'build_feature_ends',
)


# ---------------------------------------------------------------------------
# Input coercion
# ---------------------------------------------------------------------------

def as_matrix(value, name='matrix'):
    """Coerce a :class:`Tensor` or nested sequence into ``(rows, columns)`` floats.

    The returned matrix is a fresh list of lists of Python floats in logical
    row-major order, so non-contiguous or transposed tensors are read through
    their layouts correctly.
    """
    if isinstance(value, Tensor):
        shape = value.shape
        if len(shape) != 2:
            raise ValueError(f'{name} must be a rank-2 tensor, got shape {shape}')
        flat = value.values()
        rows, columns = shape
        return [list(flat[r * columns:(r + 1) * columns]) for r in range(rows)], shape
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return [], (0, 0)
        if not all(isinstance(row, (list, tuple)) for row in value):
            raise TypeError(f'{name} must be a nested sequence of rows')
        matrix = [[float(item) for item in row] for row in value]
        width = len(matrix[0])
        if width == 0 or any(len(row) != width for row in matrix):
            raise ValueError(f'{name} must be a rectangular non-empty matrix')
        return matrix, (len(matrix), width)
    raise TypeError(f'{name} must be a Tensor or nested sequence, got {type(value)!r}')


def _as_tensor(value, rank, name):
    if isinstance(value, Tensor):
        if len(value.shape) != rank:
            raise ValueError(f'{name} must be rank-{rank}, got shape {value.shape}')
        return value
    matrix, shape = as_matrix(value, name)
    return tensor(shape, [item for row in matrix for item in row])


def _feature_indices(indices, feature_count, name):
    if indices is None:
        return tuple(range(feature_count))
    result = tuple(indices)
    if len(result) == 0:
        raise ValueError(f'{name} must name at least one feature')
    checked = []
    seen = set()
    for index in result:
        if type(index) is not int:
            raise TypeError(f'{name} indices must be integers, got {type(index)!r}')
        if not 0 <= index < feature_count:
            raise IndexError(f'{name} index {index} out of range for {feature_count} features')
        if index in seen:
            raise ValueError(f'{name} contains duplicate feature index {index}')
        seen.add(index)
        checked.append(index)
    return tuple(checked)


def _strength(value, name):
    value = float(value)
    if not value == value or value in (float('inf'), float('-inf')):
        raise ValueError(f'{name} must be a finite positive strength')
    if value < 0.0:
        raise ValueError(f'{name} must be non-negative, got {value}')
    return value


# ---------------------------------------------------------------------------
# Elastic-net sparse coding (coordinate descent with soft thresholding)
# ---------------------------------------------------------------------------

def _elastic_net(sample, atoms, l1_strength, l2_strength, tolerance, max_iterations):
    """Solve one sample's elastic-net problem.

    ``sample`` has length ``E`` and ``atoms`` is an ``E x K`` matrix whose
    rows are the encoding dictionary rows.  Returns the coefficient list of
    length ``K``.
    """
    count_e = len(sample)
    count_k = len(atoms[0]) if count_e else 0
    if count_e == 0:
        raise ValueError('encoding features must not be empty')
    if len(atoms) != count_e or any(len(row) != count_k for row in atoms):
        raise ValueError('encoding dictionary shape does not match encoding features')

    columns = [[atoms[i][k] for i in range(count_e)] for k in range(count_k)]
    column_sq = [fsum(value * value for value in column) for column in columns]

    codes = [0.0] * count_k
    residual = [float(sample[i]) for i in range(count_e)]

    threshold_half = 0.5 * l1_strength
    for _ in range(max_iterations):
        max_delta = 0.0
        for k in range(count_k):
            column = columns[k]
            current = codes[k]
            # Residual with the current coordinate's contribution added back.
            residual_without = [residual[i] + column[i] * current for i in range(count_e)]
            rho = fsum(column[i] * residual_without[i] for i in range(count_e))
            denominator = column_sq[k] + l2_strength
            if denominator > 0.0:
                magnitude = abs(rho) - threshold_half
                if magnitude > 0.0:
                    updated = (magnitude / denominator) * (1.0 if rho > 0.0 else -1.0)
                else:
                    updated = 0.0
            else:
                # Degenerate zero column with no L2 strength: L1 pins it at zero.
                updated = 0.0 if l1_strength > 0.0 else current
            delta = updated - current
            if delta != 0.0:
                for i in range(count_e):
                    residual[i] -= column[i] * delta
                codes[k] = updated
                if abs(delta) > max_delta:
                    max_delta = abs(delta)
        if max_delta <= tolerance:
            break
    else:
        # Convergence is not required for correctness of the API contract, but
        # silent truncation would undermine gradient/equivalence checks.
        raise RuntimeError('elastic-net coordinate descent did not converge; '
                           'increase max_iterations or loosen tolerance')
    return codes


def elastic_net_coefficients(sample, atoms, l1_strength, l2_strength, *,
                              tolerance=1e-11, max_iterations=50000):
    """Solve the elastic-net coding problem for a single sample.

    Parameters
    ----------
    sample:
        Sequence of ``E`` encoding-feature values ``x``.
    atoms:
        ``E x K`` encoding dictionary block ``D[encoding_features, :]``.
    l1_strength, l2_strength:
        Positive (or zero) strengths of the L1 and squared-L2 penalties.
    """
    l1 = _strength(l1_strength, 'l1_strength')
    l2 = _strength(l2_strength, 'l2_strength')
    if tolerance <= 0.0:
        raise ValueError('tolerance must be positive')
    if max_iterations <= 0:
        raise ValueError('max_iterations must be positive')
    return _elastic_net([float(v) for v in sample], as_matrix(atoms, 'atoms')[0],
                        l1, l2, float(tolerance), int(max_iterations))


# A more descriptive alias used by the workflow and external callers.
elastic_net = elastic_net_coefficients
solve_elastic_net = elastic_net_coefficients


def elastic_net_codes(encoding_data, encoding_dictionary, l1_strength, l2_strength, *,
                      tolerance=1e-11, max_iterations=50000):
    """Solve elastic-net coding for a whole batch of already-selected blocks.

    ``encoding_data`` is ``(N, E)`` and ``encoding_dictionary`` is ``(E, K)``.
    Returns a :class:`Tensor` of codes with shape ``(N, K)``.
    """
    data, (rows, features) = as_matrix(encoding_data, 'encoding_data')
    dictionary, (dict_features, atoms) = as_matrix(encoding_dictionary, 'encoding_dictionary')
    if features != dict_features:
        raise ValueError('encoding data and dictionary must share the encoding feature axis')
    l1 = _strength(l1_strength, 'l1_strength')
    l2 = _strength(l2_strength, 'l2_strength')
    codes = [_elastic_net(row, dictionary, l1, l2, float(tolerance), int(max_iterations))
             for row in data]
    return tensor((rows, atoms), [value for code in codes for value in code])


def sparse_codes(data, dictionary, encoding_features, l1_strength, l2_strength, *,
                 tolerance=1e-11, max_iterations=50000):
    """Compute the shared sparse code ``C`` of shape ``(N, K)`` for the batch.

    Only ``encoding_features`` (global feature indices) of ``data`` and the
    matching rows of ``dictionary`` participate in the per-sample elastic-net
    objective.
    """
    matrix, (samples, features) = as_matrix(data, 'data')
    dict_matrix, (dict_features, atoms) = as_matrix(dictionary, 'dictionary')
    if features != dict_features:
        raise ValueError('data and dictionary must have the same feature count')
    encoding = _feature_indices(encoding_features, features, 'encoding_features')
    encoding_data = [[matrix[n][f] for f in encoding] for n in range(samples)]
    encoding_dictionary = [dict_matrix[f] for f in encoding]
    return elastic_net_codes(encoding_data, encoding_dictionary, l1_strength, l2_strength,
                             tolerance=tolerance, max_iterations=max_iterations)


sparse_encode = sparse_codes
compute_sparse_codes = sparse_codes
encode_samples = sparse_codes
solve_sparse_codes = sparse_codes


# ---------------------------------------------------------------------------
# Held-out reconstruction loss and dictionary gradients
# ---------------------------------------------------------------------------

def _resolved(data, dictionary, codes, heldout_features):
    matrix, (samples, features) = as_matrix(data, 'data')
    dict_matrix, (dict_features, atoms) = as_matrix(dictionary, 'dictionary')
    code_matrix, (code_samples, code_atoms) = as_matrix(codes, 'codes')
    if features != dict_features:
        raise ValueError('data and dictionary must have the same feature count')
    if code_samples != samples:
        raise ValueError('codes sample count does not match data')
    if code_atoms != atoms:
        raise ValueError('codes atom count does not match dictionary atom count')
    heldout = _feature_indices(heldout_features, features, 'heldout_features')
    return matrix, dict_matrix, code_matrix, heldout, samples, atoms


def heldout_residuals(data, dictionary, codes, heldout_features):
    """Return the held-out residual matrix ``R`` of shape ``(N, |H|)`` as a Tensor."""
    matrix, dict_matrix, code_matrix, heldout, samples, atoms = _resolved(
        data, dictionary, codes, heldout_features)
    values = []
    for n in range(samples):
        code = code_matrix[n]
        for f in heldout:
            prediction = fsum(dict_matrix[f][k] * code[k] for k in range(atoms))
            values.append(matrix[n][f] - prediction)
    return tensor((samples, len(heldout)), values)


def heldout_loss(data, dictionary, codes, heldout_features):
    """Mean squared reconstruction error over every batch/held-out feature entry."""
    residuals = heldout_residuals(data, dictionary, codes, heldout_features)
    total = fsum(value * value for value in residuals.values())
    count = residuals.shape[0] * residuals.shape[1]
    return total / count


# Descriptive aliases.
held_out_loss = heldout_loss
holdout_loss = heldout_loss
held_out_mse = heldout_loss
mean_squared_reconstruction_error = heldout_loss
reconstruction_mse = heldout_loss


def dictionary_gradient(data, dictionary, codes, heldout_features, *, full_shape=True):
    """Exact gradient of :func:`heldout_loss` w.r.t. the dictionary.

    With ``full_shape=True`` (default) the result has the dictionary shape
    ``(F, K)``; rows outside ``heldout_features`` are zero because the held-out
    loss only reconstructs those features.  With ``full_shape=False`` the
    result has shape ``(|H|, K)`` in the order of ``heldout_features``.
    """
    matrix, dict_matrix, code_matrix, heldout, samples, atoms = _resolved(
        data, dictionary, codes, heldout_features)
    residual = [[matrix[n][f] - fsum(dict_matrix[f][k] * code_matrix[n][k]
                                     for k in range(atoms))
                 for f in heldout] for n in range(samples)]
    scale = -2.0 / (samples * len(heldout))
    if full_shape:
        gradient = [[0.0] * atoms for _ in range(len(dict_matrix))]
        for position, f in enumerate(heldout):
            for k in range(atoms):
                gradient[f][k] = scale * fsum(
                    residual[n][position] * code_matrix[n][k] for n in range(samples))
        return tensor((len(dict_matrix), atoms),
                      [value for row in gradient for value in row])
    gradient = [[scale * fsum(residual[n][position] * code_matrix[n][k]
                               for n in range(samples))
                 for k in range(atoms)] for position in range(len(heldout))]
    return tensor((len(heldout), atoms), [value for row in gradient for value in row])


dictionary_gradients = dictionary_gradient
dict_gradient = dictionary_gradient


# ---------------------------------------------------------------------------
# One-call centralized evaluation and dictionary training
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class SparseDictionaryResult:
    """Outcome of one centralized coding + held-out evaluation round."""

    loss: float
    codes: Tensor
    gradient: Tensor
    encoding_features: tuple[int, ...]
    heldout_features: tuple[int, ...]
    l1_strength: float
    l2_strength: float

    @property
    def dictionary_gradient(self):
        return self.gradient


def sparse_dictionary(data, dictionary, encoding_features, heldout_features,
                       l1_strength, l2_strength, *, tolerance=1e-11,
                       max_iterations=50000):
    """Run sparse coding on encoding features and score held-out reconstruction.

    Returns a :class:`SparseDictionaryResult` with the mean held-out squared
    error, the shared codes ``(N, K)`` and the full ``(F, K)`` dictionary
    gradient of that loss.
    """
    l1 = _strength(l1_strength, 'l1_strength')
    l2 = _strength(l2_strength, 'l2_strength')
    _, (_, feature_count) = as_matrix(data, 'data')
    encoding = _feature_indices(encoding_features, feature_count, 'encoding_features')
    heldout = _feature_indices(heldout_features, feature_count, 'heldout_features')
    overlap = set(encoding) & set(heldout)
    if overlap:
        raise ValueError(
            f'encoding and held-out features must be disjoint; overlap {sorted(overlap)}')
    codes = sparse_codes(data, dictionary, encoding, l1, l2,
                         tolerance=tolerance, max_iterations=max_iterations)
    loss = heldout_loss(data, dictionary, codes, heldout)
    gradient = dictionary_gradient(data, dictionary, codes, heldout)
    return SparseDictionaryResult(
        loss=loss,
        codes=codes,
        gradient=gradient,
        encoding_features=encoding,
        heldout_features=heldout,
        l1_strength=l1,
        l2_strength=l2,
    )


evaluate_sparse_dictionary = sparse_dictionary


def dictionary_gradient_step(dictionary, gradient, learning_rate):
    """Return ``dictionary - learning_rate * gradient`` as a new Tensor."""
    current, shape = as_matrix(dictionary, 'dictionary')
    grad, grad_shape = as_matrix(gradient, 'gradient')
    if shape != grad_shape:
        raise ValueError('dictionary and gradient shapes must match')
    if learning_rate <= 0.0:
        raise ValueError('learning_rate must be positive')
    updated = [[current[i][k] - learning_rate * grad[i][k]
                for k in range(shape[1])] for i in range(shape[0])]
    return tensor(shape, [value for row in updated for value in row])


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Dictionary after training plus the held-out loss history."""

    dictionary: Tensor
    losses: tuple[float, ...]
    codes: Tensor
    gradient: Tensor

    @property
    def final_loss(self):
        return self.losses[-1] if self.losses else None


def train_sparse_dictionary(data, dictionary, encoding_features, heldout_features,
                            l1_strength, l2_strength, *, learning_rate=0.1,
                            steps=100, tolerance=1e-11, max_iterations=50000,
                            line_search=True):
    """Alternate elastic-net coding with a gradient step on the dictionary.

    Each round re-solves the shared codes from the current dictionary's
    encoding rows, evaluates the held-out MSE and its exact dictionary
    gradient, then updates every dictionary row with gradient descent.  Only
    held-out rows receive a nonzero gradient from the stated loss.

    When ``line_search`` is enabled (default), the requested learning rate is
    used as the initial trial step and halved until the candidate dictionary
    strictly lowers the held-out loss with the current codes; this keeps the
    iteration stable across feature scales.  Pass ``line_search=False`` for
    the bare fixed-step update.
    """
    if steps <= 0:
        raise ValueError('steps must be positive')
    if learning_rate <= 0.0:
        raise ValueError('learning_rate must be positive')
    current = _as_tensor(dictionary, 2, 'dictionary')
    history = []
    result = None
    for _ in range(int(steps)):
        result = sparse_dictionary(data, current, encoding_features, heldout_features,
                                   l1_strength, l2_strength,
                                   tolerance=tolerance, max_iterations=max_iterations)
        history.append(result.loss)
        if line_search:
            trial = float(learning_rate)
            updated = dictionary_gradient_step(current, result.gradient, trial)
            for _backtrack in range(60):
                candidate_loss = heldout_loss(data, updated, result.codes, heldout_features)
                if candidate_loss < result.loss:
                    break
                trial *= 0.5
                updated = dictionary_gradient_step(current, result.gradient, trial)
            current = updated
        else:
            current = dictionary_gradient_step(current, result.gradient, learning_rate)
    return TrainingResult(dictionary=current, losses=tuple(history),
                          codes=result.codes, gradient=result.gradient)


fit_sparse_dictionary = train_sparse_dictionary


# ---------------------------------------------------------------------------
# Distributed ends: feature shards with independent sample/feature permutations
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class SparseEnd:
    """One end holding a feature shard.

    ``samples`` is the local sample-feature block of shape ``(N_e, F_e)`` and
    ``dictionary`` is the aligned block of dictionary rows of shape
    ``(F_e, K)``: local feature column ``j`` and dictionary row ``j`` describe
    the same global feature.

    ``feature_ids[j]`` is the global feature index of local feature ``j``
    (default: ``0..F_e-1``).  ``sample_ids[r]`` is the global sample index of
    local sample row ``r`` (default: ``0..N_e-1``).  Passing permuted id maps
    lets an end present independently rearranged samples and features while
    the routed gradients stay aligned with the end's local tensors.
    """

    samples: Tensor
    dictionary: Tensor
    feature_ids: tuple[int, ...] = ()
    sample_ids: tuple[int, ...] = ()
    name: str = ''

    def __post_init__(self):
        samples = _as_tensor(self.samples, 2, 'samples')
        dictionary = _as_tensor(self.dictionary, 2, 'dictionary')
        sample_rows, feature_columns = samples.shape
        dictionary_rows, atoms = dictionary.shape
        if feature_columns != dictionary_rows:
            raise ValueError(
                f'end {self.name or "<unnamed>"}: sample feature count {feature_columns} '
                f'does not match dictionary row count {dictionary_rows}')
        feature_ids = tuple(self.feature_ids) if self.feature_ids else tuple(range(feature_columns))
        sample_ids = tuple(self.sample_ids) if self.sample_ids else tuple(range(sample_rows))
        if len(feature_ids) != feature_columns:
            raise ValueError('feature_ids length must match the end feature count')
        if len(sample_ids) != sample_rows:
            raise ValueError('sample_ids length must match the end sample count')
        for index in feature_ids:
            if type(index) is not int or index < 0:
                raise ValueError('feature_ids must be non-negative integers')
        for index in sample_ids:
            if type(index) is not int or index < 0:
                raise ValueError('sample_ids must be non-negative integers')
        object.__setattr__(self, 'samples', samples)
        object.__setattr__(self, 'dictionary', dictionary)
        object.__setattr__(self, 'feature_ids', feature_ids)
        object.__setattr__(self, 'sample_ids', sample_ids)

    @property
    def feature_count(self):
        return len(self.feature_ids)

    @property
    def sample_count(self):
        return len(self.sample_ids)


End = SparseEnd
FeatureEnd = SparseEnd
Endpoint = SparseEnd
Shard = SparseEnd
Worker = SparseEnd
Node = SparseEnd
Client = SparseEnd
Party = SparseEnd
Device = SparseEnd


def _coerce_end(end):
    if isinstance(end, SparseEnd):
        return end
    if isinstance(end, dict):
        return SparseEnd(**end)
    raise TypeError('ends must be SparseEnd instances or mapping arguments for SparseEnd')


@dataclass(frozen=True, slots=True)
class DistributedSparseResult:
    """Aggregated loss, canonical codes and per-end routed dictionary gradients."""

    loss: float
    codes: Tensor
    gradients: tuple[Tensor, ...]
    end_losses: tuple[float, ...]
    end_squared_errors: tuple[float, ...]
    gradient: Tensor
    num_samples: int
    num_features: int
    heldout_feature_count: int

    # Convenience aliases for callers that prefer the "end" vocabulary.
    @property
    def end_gradients(self):
        return self.gradients

    @property
    def per_end_gradients(self):
        return self.gradients

    @property
    def gradient_per_end(self):
        return self.gradients


def _ends_partition(ends, num_features):
    """Validate that end feature ids form a disjoint partition of 0..F-1."""
    all_ids = []
    for end in ends:
        all_ids.extend(end.feature_ids)
    if num_features is None:
        num_features = max(all_ids) + 1 if all_ids else 0
    if not all(0 <= index < num_features for index in all_ids):
        raise IndexError('end feature id outside the global feature range')
    if len(set(all_ids)) != len(all_ids):
        raise ValueError('end feature shards must be disjoint: a feature is held by two ends')
    if set(all_ids) != set(range(num_features)):
        missing = sorted(set(range(num_features)) - set(all_ids))
        raise ValueError(f'end feature shards do not cover all features; missing {missing[:10]}')
    return num_features


def _assemble_encoding_codes(ends, encoding, num_samples, l1, l2, tolerance, max_iterations):
    """Gather the global encoding block from ends and solve shared codes."""
    # Global encoding feature -> (end index, local column).
    owner = {}
    for end_index, end in enumerate(ends):
        for local_column, global_feature in enumerate(end.feature_ids):
            owner[global_feature] = (end_index, local_column)

    encoding_owners = [owner[feature] for feature in encoding]
    atom_count = ends[0].dictionary.shape[1]
    if any(end.dictionary.shape[1] != atom_count for end in ends):
        raise ValueError('all ends must use the same dictionary atom count K')

    # Map each end's local sample rows to global sample indices.
    encoding_data = [[0.0] * len(encoding) for _ in range(num_samples)]
    encoding_dictionary = [[0.0] * atom_count for _ in range(len(encoding))]
    for position, feature in enumerate(encoding):
        end_index, local_column = encoding_owners[position]
        end = ends[end_index]
        for k in range(atom_count):
            encoding_dictionary[position][k] = end.dictionary.at(local_column, k)
        for local_row in range(end.sample_count):
            global_sample = end.sample_ids[local_row]
            if not 0 <= global_sample < num_samples:
                raise IndexError('sample id outside the batch sample range')
            encoding_data[global_sample][position] = end.samples.at(local_row, local_column)

    codes = [_elastic_net(row, encoding_dictionary, l1, l2, tolerance, max_iterations)
             for row in encoding_data]
    return tensor((num_samples, atom_count), [value for code in codes for value in code]), atom_count


def distributed_sparse(ends, *, encoding_features, heldout_features,
                       l1_strength, l2_strength, num_samples=None,
                       num_features=None, tolerance=1e-11, max_iterations=50000):
    """Evaluate the sparse-dictionary loss across permuted feature ends.

    Each end keeps its sample block and dictionary rows in its own local
    (possibly independently permuted) order.  The shared codes are solved from
    the assembled encoding features; the held-out loss and each end's
    dictionary gradient are then computed from the end's local tensors using
    the codes reordered through the end's sample map.  Returned gradient
    tensors align row-for-row with ``end.dictionary``.

    The scalar loss and the canonical full gradient are identical to running
    :func:`sparse_dictionary` on the centrally assembled arrays (up to
    floating-point summation order).
    """
    ends = tuple(_coerce_end(end) for end in ends)
    if not ends:
        raise ValueError('at least one end is required')
    l1 = _strength(l1_strength, 'l1_strength')
    l2 = _strength(l2_strength, 'l2_strength')

    num_features = _ends_partition(ends, num_features)
    encoding = _feature_indices(encoding_features, num_features, 'encoding_features')
    heldout = _feature_indices(heldout_features, num_features, 'heldout_features')
    if len(heldout) == 0:
        raise ValueError('heldout_features must name at least one feature')
    overlap = set(encoding) & set(heldout)
    if overlap:
        raise ValueError(f'encoding and held-out features must be disjoint; overlap {sorted(overlap)}')

    if num_samples is None:
        num_samples = max((sample_id for end in ends for sample_id in end.sample_ids), default=-1) + 1
    if num_samples <= 0:
        raise ValueError('num_samples must be positive')
    for end in ends:
        if sorted(end.sample_ids) != list(range(num_samples)):
            raise ValueError(
                f'end {end.name or "<unnamed>"} sample_ids must be a permutation of '
                f'0..{num_samples - 1}; each end holds the full batch with its own row order')

    codes, atom_count = _assemble_encoding_codes(
        ends, encoding, num_samples, l1, l2, float(tolerance), int(max_iterations))
    code_matrix, _ = as_matrix(codes, 'codes')

    denominator = num_samples * len(heldout)
    scale = -2.0 / denominator
    heldout_set = set(heldout)
    end_gradients = []
    end_losses = []
    end_numerators = []
    canonical_gradient = [[0.0] * atom_count for _ in range(num_features)]

    for end in ends:
        local_rows = end.sample_count
        local_features = end.feature_count
        local_codes = [code_matrix[end.sample_ids[r]] for r in range(local_rows)]
        grad = [[0.0] * atom_count for _ in range(local_features)]
        numerator_terms = []
        # Local held-out columns, preserving the end's own feature order.
        held_local = [(j, global_feature) for j, global_feature in enumerate(end.feature_ids)
                      if global_feature in heldout_set]
        for local_column, global_feature in held_local:
            residuals = []
            for local_row in range(local_rows):
                prediction = fsum(end.dictionary.at(local_column, k)
                                 * local_codes[local_row][k] for k in range(atom_count))
                residual = end.samples.at(local_row, local_column) - prediction
                residuals.append(residual)
                numerator_terms.append(residual * residual)
            for k in range(atom_count):
                grad[local_column][k] = scale * fsum(
                    residuals[local_row] * local_codes[local_row][k]
                    for local_row in range(local_rows))
            canonical_gradient[global_feature] = grad[local_column][:]
        numerator = fsum(numerator_terms)
        end_numerators.append(numerator)
        end_losses.append(numerator / denominator)
        end_gradients.append(tensor((local_features, atom_count),
                                   [value for row in grad for value in row]))

    loss = fsum(end_numerators) / denominator
    gradient = tensor((num_features, atom_count),
                      [value for row in canonical_gradient for value in row])
    return DistributedSparseResult(
        loss=loss,
        codes=codes,
        gradients=tuple(end_gradients),
        end_losses=tuple(end_losses),
        end_squared_errors=tuple(end_numerators),
        gradient=gradient,
        num_samples=num_samples,
        num_features=num_features,
        heldout_feature_count=len(heldout),
    )


distributed_sparse_dictionary = distributed_sparse
evaluate_ends = distributed_sparse
sparse_dictionary_ends = distributed_sparse
distributed_evaluation = distributed_sparse


def build_feature_ends(data, dictionary, feature_blocks, *, sample_permutations=None,
                      feature_permutations=None, names=None):
    """Build :class:`SparseEnd` shards from centralized arrays.

    ``feature_blocks`` is a sequence of global-feature index tuples partitioning
    ``range(F)``.  ``sample_permutations`` and ``feature_permutations`` are
    optional per-end permutations (each a permutation of the block's positions);
    when omitted the corresponding axis stays in canonical order.  This is a
    test/demo helper for the independent-rearrangement invariant.
    """
    matrix, (samples, features) = as_matrix(data, 'data')
    dict_matrix, (dict_features, atoms) = as_matrix(dictionary, 'dictionary')
    if features != dict_features:
        raise ValueError('data and dictionary feature counts must match')
    blocks = tuple(tuple(block) for block in feature_blocks)
    flattened = [index for block in blocks for index in block]
    if sorted(flattened) != list(range(features)) or len(flattened) != features:
        raise ValueError('feature_blocks must partition all global features exactly once')
    if sample_permutations is not None and len(sample_permutations) != len(blocks):
        raise ValueError('one sample permutation per end is required')
    if feature_permutations is not None and len(feature_permutations) != len(blocks):
        raise ValueError('one feature permutation per end is required')
    if names is not None and len(names) != len(blocks):
        raise ValueError('one name per end is required')

    ends = []
    for index, block in enumerate(blocks):
        sample_perm = (tuple(sample_permutations[index]) if sample_permutations is not None
                       else tuple(range(samples)))
        feature_perm = (tuple(feature_permutations[index]) if feature_permutations is not None
                        else tuple(range(len(block))))
        if sorted(sample_perm) != list(range(samples)):
            raise ValueError(f'end {index}: sample permutation must permute all samples')
        if sorted(feature_perm) != list(range(len(block))):
            raise ValueError(f'end {index}: feature permutation must permute the block')
        local_feature_ids = [block[p] for p in feature_perm]
        local_data = [[matrix[r][block[p]] for p in feature_perm] for r in sample_perm]
        local_dict = [dict_matrix[block[p]] for p in feature_perm]
        name = names[index] if names is not None else f'end-{index}'
        ends.append(SparseEnd(
            tensor((len(sample_perm), len(block)), [v for row in local_data for v in row]),
            tensor((len(block), atoms), [v for row in local_dict for v in row]),
            feature_ids=tuple(local_feature_ids),
            sample_ids=tuple(sample_perm),
            name=name,
        ))
    return tuple(ends)


# ---------------------------------------------------------------------------
# Stateful model convenience wrapper
# ---------------------------------------------------------------------------

class SparseDictionaryModel:
    """A configured sparse dictionary holding its current ``(F, K)`` rows.

    This is the object-oriented counterpart of the functional API: construct it
    with the dictionary and the encoding/held-out feature roles, then call
    :meth:`codes`, :meth:`loss`, :meth:`gradient`, :meth:`evaluate` or
    :meth:`fit`.  Every method delegates to the same pure functions used by the
    centralized and distributed entry points, so numerical results coincide.
    """

    def __init__(self, dictionary, encoding_features, heldout_features,
                 l1_strength=0.1, l2_strength=0.1, *, tolerance=1e-11,
                 max_iterations=50000):
        self.dictionary = _as_tensor(dictionary, 2, 'dictionary')
        _, (feature_count, _atom_count) = as_matrix(self.dictionary, 'dictionary')
        self.encoding_features = _feature_indices(
            encoding_features, feature_count, 'encoding_features')
        self.heldout_features = _feature_indices(
            heldout_features, feature_count, 'heldout_features')
        overlap = set(self.encoding_features) & set(self.heldout_features)
        if overlap:
            raise ValueError(
                f'encoding and held-out features must be disjoint; overlap {sorted(overlap)}')
        self.l1_strength = _strength(l1_strength, 'l1_strength')
        self.l2_strength = _strength(l2_strength, 'l2_strength')
        self.tolerance = float(tolerance)
        self.max_iterations = int(max_iterations)

    def codes(self, data):
        return sparse_codes(data, self.dictionary, self.encoding_features,
                            self.l1_strength, self.l2_strength,
                            tolerance=self.tolerance, max_iterations=self.max_iterations)

    def loss(self, data, codes=None):
        if codes is None:
            codes = self.codes(data)
        return heldout_loss(data, self.dictionary, codes, self.heldout_features)

    def gradient(self, data, codes=None):
        if codes is None:
            codes = self.codes(data)
        return dictionary_gradient(data, self.dictionary, codes, self.heldout_features)

    def evaluate(self, data):
        return sparse_dictionary(data, self.dictionary, self.encoding_features,
                                 self.heldout_features, self.l1_strength,
                                 self.l2_strength, tolerance=self.tolerance,
                                 max_iterations=self.max_iterations)

    def gradient_step(self, data, learning_rate):
        """Recompute codes/loss/gradient and apply one dictionary gradient step."""
        result = self.evaluate(data)
        self.dictionary = dictionary_gradient_step(
            self.dictionary, result.gradient, learning_rate)
        return result

    def fit(self, data, *, learning_rate=0.1, steps=100):
        """Run alternating coding + dictionary gradient descent in place."""
        training = train_sparse_dictionary(
            data, self.dictionary, self.encoding_features, self.heldout_features,
            self.l1_strength, self.l2_strength, learning_rate=learning_rate,
            steps=steps, tolerance=self.tolerance, max_iterations=self.max_iterations)
        self.dictionary = training.dictionary
        return training


# Common class-style alias for callers that name the model after the task.
SparseDictionary = SparseDictionaryModel
