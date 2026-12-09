"""Weighted ridge regression over feature-partitioned tensor views.

Feature columns may be held by different work parties as separate tensors.  Rows
are matched by sample identifier, so every party may store (and reorder) its rows
independently of the others and of a centralized copy.  Coefficients are keyed
by feature identifier rather than by column position, which lets a fitted model
score a new batch whose features have been re-partitioned or reordered.

The fitted model minimizes

    sum_i weight_i * (target_i - intercept - sum_j coef_j * x_ij) ** 2
    + penalty * sum_j coef_j ** 2

over one batch-wide intercept and per-feature coefficients.  The intercept is
never penalized.  Since it is unpenalized it decouples from the slope: the
coefficients solve the centered weighted normal equations and the intercept is
recovered from the weighted means.

Every reduction uses ``math.fsum`` (a correctly rounded sum), so a fitted model
depends only on the multiset of samples and features, not on the row order of
any party or on how the features were split between parties.
"""
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import fsum, isfinite
from numbers import Real

from .partition import canonical_features, feature_union, normalize, sample_order
from .view import Tensor


class Scores(tuple):
    """Scores tagged with the sample identifiers they correspond to.

    The tuple follows the batch sample order.  Integer and slice keys stay
    positional, while any other key is looked up among the sample identifiers,
    so ``scores[sample_label]`` finds one sample's score.
    """

    sample_ids: tuple | None

    def __new__(cls, values, sample_ids=None):
        obj = super().__new__(cls, (float(value) for value in values))
        obj.sample_ids = None if sample_ids is None else tuple(sample_ids)
        return obj

    def __getitem__(self, key):
        if isinstance(key, (int, slice)):
            return super().__getitem__(key)
        if self.sample_ids is None:
            raise KeyError(key)
        try:
            position = self.sample_ids.index(key)
        except ValueError:
            raise KeyError(key) from None
        return super().__getitem__(position)


@dataclass(frozen=True, slots=True)
class RidgeModel:
    """A fitted weighted ridge model with one batch-wide intercept.

    ``coefficients`` maps each feature identifier to its weight.  Iteration
    order is the training feature order and is preserved so scoring is
    reproducible.
    """

    intercept: float
    coefficients: dict = field(default_factory=dict)
    penalty: float = 0.0
    weights_sum: float = 0.0
    samples: int = 0

    @property
    def feature_ids(self):
        return tuple(self.coefficients)

    def coefficient(self, feature):
        """The coefficient for ``feature`` (0.0 when it was not trained)."""
        return self.coefficients.get(feature, 0.0)

    def score(self, partitions, *, feature_ids=None, sample_ids=None, order=None):
        return score(self, partitions, feature_ids=feature_ids,
                     sample_ids=sample_ids, order=order)

    predict = score


def _real(value, what):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f'{what} must be real numbers')
    value = float(value)
    if not isfinite(value):
        raise ValueError(f'{what} must be finite')
    return value


def _aligned(values, order, what):
    """Return ``values`` as floats aligned to ``order``.

    A mapping is keyed by sample identifier.  A sequence (or one-dimensional
    tensor) is interpreted in the batch sample order.  Label-keyed mappings are
    the robust choice when parties may reorder their own rows.
    """
    if isinstance(values, Mapping):
        try:
            return tuple(_real(values[sample], what) for sample in order)
        except KeyError as error:
            raise ValueError(f'{what} missing for sample {error.args[0]!r}') from None
    if isinstance(values, Tensor):
        if len(values.shape) == 2 and values.shape[1] == 1:
            raw = values.values()
        elif len(values.shape) == 1:
            raw = values.values()
        else:
            raise ValueError(f'{what} must be one-dimensional')
    else:
        if isinstance(values, (str, bytes)):
            raise ValueError(f'{what} must be a sequence of numbers')
        try:
            raw = tuple(values)
        except TypeError:
            raise ValueError(f'{what} must be a sequence of numbers') from None
    if len(raw) != len(order):
        raise ValueError(f'{what} length does not match the sample count')
    return tuple(_real(value, what) for value in raw)


def _weighted_mean(values, weight, total):
    return fsum(w * value for w, value in zip(weight, values)) / total


def _solve(matrix, rhs):
    """Solve ``matrix @ x = rhs`` (Gauss-Jordan elimination, partial pivoting)."""
    n = len(rhs)
    augmented = [list(row) + [value] for row, value in zip(matrix, rhs)]
    scale = max((abs(entry) for row in matrix for entry in row), default=0.0)
    tolerance = scale * 1e-13
    for column in range(n):
        pivot = max(range(column, n), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) <= tolerance:
            raise ValueError('normal equations are singular; increase the penalty')
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        for index in range(column, n + 1):
            augmented[column][index] /= divisor
        for row in range(n):
            if row == column:
                continue
            factor = augmented[row][column]
            if not factor:
                continue
            for index in range(column, n + 1):
                augmented[row][index] -= factor * augmented[column][index]
    return [augmented[row][n] for row in range(n)]


def _locate(blocks):
    """Map each feature label to its block view, row map, and column."""
    located = {}
    for block in blocks:
        rows = {label: row for row, label in enumerate(block.sample_ids)}
        for column, feature in enumerate(block.feature_ids):
            located[feature] = (block.features, rows, column)
    return located


def _columns(blocks, order, features):
    """Read every feature column in canonical sample order, without copying blocks."""
    located = _locate(blocks)
    return [tuple(view.at(rows[sample], column) for sample in order)
            for view, rows, column in (located[feature] for feature in features)]


def fit(partitions, targets, weights=None, *, penalty, feature_ids=None, sample_ids=None,
        order=None, intercept=True):
    """Fit a weighted ridge model over feature-partitioned data.

    Parameters
    ----------
    partitions:
        A single tensor, a mapping of feature label to column values, or a
        sequence of blocks.  A block is a :class:`stridequay.partition.Partition`,
        a tensor, a ``(tensor, feature_labels)`` pair, a ``(tensor, feature_labels,
        sample_labels)`` triple, or a mapping of feature label to column values
        (which relies on the block's ``sample_ids``).  Defaults are positional.
    targets:
        Per-sample targets: a mapping keyed by sample label, a one-dimensional
        tensor, or a sequence in batch sample order.
    weights:
        Nonnegative per-sample weights (default uniform), aligned like ``targets``.
    penalty:
        Positive strength of the squared coefficient penalty.  The intercept is
        exempt.
    feature_ids, sample_ids:
        Optional labels overriding positional defaults (per block when several).
    order:
        Optional canonical sample order for sequence targets and weights; labels
        still decide row alignment.
    intercept:
        When false, no intercept is fitted and its value is 0.

    Returns a :class:`RidgeModel`.
    """
    if isinstance(penalty, bool) or not isinstance(penalty, Real):
        raise ValueError('penalty must be a real number')
    penalty = float(penalty)
    if not isfinite(penalty) or penalty <= 0:
        raise ValueError('penalty must be a positive finite strength')
    blocks = normalize(partitions, feature_ids, sample_ids)
    canonical = sample_order(blocks, order)
    target = _aligned(targets, canonical, 'targets')
    if weights is None:
        weight = (1.0,) * len(canonical)
    else:
        weight = _aligned(weights, canonical, 'weights')
    if any(w < 0 for w in weight):
        raise ValueError('weights must be nonnegative')
    total = fsum(weight)
    if not total > 0:
        raise ValueError('weights must carry positive total mass')

    features = canonical_features(feature_union(blocks))
    columns = _columns(blocks, canonical, features)
    for feature, column in zip(features, columns):
        if any(not isfinite(value) for value in column):
            raise ValueError(f'feature {feature!r} contains non-finite values')

    if intercept:
        target_mean = _weighted_mean(target, weight, total)
        centered_target = tuple(value - target_mean for value in target)
        means = tuple(_weighted_mean(column, weight, total) for column in columns)
        centered = tuple(tuple(value - mean for value in column)
                         for column, mean in zip(columns, means))
    else:
        target_mean = 0.0
        centered_target = target
        means = (0.0,) * len(features)
        centered = tuple(columns)

    n = len(features)
    if n:
        gram = [[fsum(w * left[i] * right[i] for i, w in enumerate(weight))
                 for right in centered] for left in centered]
        for index in range(n):
            gram[index][index] += penalty
        rhs = [fsum(w * column[i] * centered_target[i] for i, w in enumerate(weight))
               for column in centered]
        solution = _solve(gram, rhs)
        coefficients = {feature: float(value) for feature, value in zip(features, solution)}
        slope_offset = fsum(value * mean for value, mean in zip(solution, means))
    else:
        coefficients = {}
        slope_offset = 0.0

    intercept_value = target_mean - slope_offset if intercept else 0.0
    return RidgeModel(intercept=float(intercept_value), coefficients=coefficients,
                      penalty=penalty, weights_sum=float(total), samples=len(canonical))


def score(model, partitions, *, feature_ids=None, sample_ids=None, order=None):
    """Score a batch, aligning rows by sample and columns by feature.

    Returns :class:`Scores` in the batch sample order, tagged with the sample
    identifiers.  The batch must hold exactly the features the model was trained
    on, in any order and split across any number of partitions; every partition
    must cover the same samples.
    """
    if not isinstance(model, RidgeModel):
        raise ValueError('a fitted ridge model is required')
    blocks = normalize(partitions, feature_ids, sample_ids)
    canonical = sample_order(blocks, order)
    wanted = tuple(model.coefficients)
    present = feature_union(blocks)
    missing = [feature for feature in wanted if feature not in present]
    if missing:
        raise ValueError(f'missing features for scoring: {missing!r}')
    unknown = [feature for feature in present if feature not in model.coefficients]
    if unknown:
        raise ValueError(f'model has no coefficient for features: {unknown!r}')
    located = _locate(blocks)
    values = []
    for sample in canonical:
        terms = [model.intercept]
        for feature in wanted:
            view, rows, column = located[feature]
            terms.append(model.coefficients[feature] * view.at(rows[sample], column))
        values.append(fsum(terms))
    return Scores(values, canonical)


train = fit
ridge = fit
fit_ridge = fit
weighted_ridge = fit
