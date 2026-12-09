"""Feature partitions labelled by sample and feature identifiers.

A batch of samples can be split so that different work parties hold different
feature columns.  Rows are identified by sample labels and columns by feature
labels, so the storage order of any party is irrelevant: consumers align rows by
sample label and columns by feature label before doing any arithmetic.
"""
from collections.abc import Mapping
from dataclasses import dataclass

from .creation import tensor
from .view import Tensor


@dataclass(frozen=True, slots=True)
class Partition:
    """One party's feature block: rows keyed by samples, columns by features."""

    features: Tensor
    feature_ids: tuple
    sample_ids: tuple

    def __post_init__(self):
        # Coerce (possibly one-shot) label iterables once so the block stays
        # reusable across repeated fits and scores.
        if not isinstance(self.feature_ids, tuple):
            object.__setattr__(self, 'feature_ids', tuple(self.feature_ids))
        if not isinstance(self.sample_ids, tuple):
            object.__setattr__(self, 'sample_ids', tuple(self.sample_ids))


def _label_sequence(labels, what):
    if isinstance(labels, (str, bytes)):
        raise ValueError(f'{what} labels must be a sequence, not a string')
    try:
        return tuple(labels)
    except TypeError:
        raise ValueError(f'{what} labels must be a sequence') from None


def checked_labels(labels, count, what):
    """Return ``labels`` as a tuple of ``count`` distinct hashable labels."""
    labels = _label_sequence(labels, what)
    if len(labels) != count:
        raise ValueError(f'{what} label count does not match the {count} entries')
    for label in labels:
        try:
            hash(label)
        except TypeError:
            raise ValueError(f'{what} labels must be hashable') from None
    if len(set(labels)) != len(labels):
        raise ValueError(f'{what} labels must be distinct')
    return labels


def _is_label_list(item):
    return isinstance(item, (list, tuple)) and not isinstance(item, (str, bytes))


def _matrix(features):
    """Coerce a tensor to a ``(samples, features)`` matrix without copying."""
    if not isinstance(features, Tensor):
        raise ValueError('feature blocks must be tensor views')
    if len(features.shape) == 1:
        return features.with_layout(_column_layout(features))
    if len(features.shape) != 2:
        raise ValueError('feature blocks must be one- or two-dimensional')
    return features


def _column_layout(view):
    from .layout import Layout
    return Layout((view.shape[0], 1), (view.layout.strides[0], 0), view.layout.offset)


def _checked_partition(block):
    features = _matrix(block.features)
    rows, width = features.shape
    feature_ids = checked_labels(block.feature_ids, width, 'feature')
    sample_ids = checked_labels(block.sample_ids, rows, 'sample')
    return Partition(features, feature_ids, sample_ids)


def _from_mapping(columns, sample_ids):
    """Build a block from a mapping feature label -> one column of values."""
    if sample_ids is None:
        raise ValueError('named feature columns require sample labels')
    sample_ids = _label_sequence(sample_ids, 'sample')
    checked_labels(sample_ids, len(sample_ids), 'sample')
    names = tuple(columns)
    checked_labels(names, len(names), 'feature')
    rows = len(sample_ids)
    entries = []
    for name in names:
        column = columns[name]
        if isinstance(column, Tensor):
            if len(column.shape) != 1:
                raise ValueError('named feature columns must be one-dimensional')
            if column.shape[0] != rows:
                raise ValueError('named feature column length does not match sample count')
            entries.append(column.values())
        else:
            if isinstance(column, (str, bytes)):
                raise ValueError('named feature columns must be numeric sequences')
            entries.append(tuple(column))
        if len(entries[-1]) != rows:
            raise ValueError('named feature column length does not match sample count')
    # ``entries`` is feature-major; rebuild it sample-major for the tensor.
    ordered = []
    for row in range(rows):
        for values in entries:
            ordered.append(float(values[row]))
    return Partition(tensor((rows, len(names)), ordered), names, sample_ids)


def _from_tensor(block, feature_ids, sample_ids):
    block = _matrix(block)
    rows, width = block.shape
    if feature_ids is None:
        feature_ids = tuple(range(width))
    if sample_ids is None:
        sample_ids = tuple(range(rows))
    return _checked_partition(Partition(block, tuple(feature_ids), tuple(sample_ids)))


def _from_sequence(entry, feature_ids, sample_ids):
    """``(tensor, feature_ids[, sample_ids])`` in either order."""
    if not isinstance(entry, (tuple, list)) or len(entry) not in (2, 3):
        raise ValueError('feature blocks must be tensors, partitions, or label pairs')
    if isinstance(entry[0], Tensor):
        tensor_block, ids = entry[0], entry[1]
    elif isinstance(entry[1], Tensor):
        tensor_block, ids = entry[1], entry[0]
    else:
        raise ValueError('a label pair must contain a tensor')
    samples = entry[2] if len(entry) == 3 else sample_ids
    if feature_ids is not None and tuple(feature_ids) != tuple(ids):
        raise ValueError('conflicting feature labels')
    return _from_tensor(tensor_block, ids, samples)


def _entry(entry, feature_ids, sample_ids):
    if isinstance(entry, Partition):
        block = _checked_partition(entry)
        if feature_ids is not None and tuple(feature_ids) != block.feature_ids:
            raise ValueError('conflicting feature labels')
        if sample_ids is not None and tuple(sample_ids) != block.sample_ids:
            raise ValueError('conflicting sample labels')
        return block
    if isinstance(entry, Tensor):
        return _from_tensor(entry, feature_ids, sample_ids)
    if isinstance(entry, Mapping):
        if feature_ids is not None:
            raise ValueError('a feature mapping already carries its feature labels')
        return _from_mapping(entry, sample_ids)
    return _from_sequence(entry, feature_ids, sample_ids)


def normalize(partitions, feature_ids=None, sample_ids=None):
    """Return a tuple of checked :class:`Partition` objects.

    ``partitions`` may be a single tensor, a mapping of feature label to column,
    or a sequence of blocks.  A block is a :class:`Partition`, a tensor, a
    ``(tensor, feature_labels)`` pair, a ``(tensor, feature_labels, sample_labels)``
    triple, or a mapping of feature label to column values (which then relies on
    the ``sample_ids`` keyword).
    """
    if isinstance(partitions, (Tensor, Mapping, Partition)):
        partitions = (partitions,)
    else:
        if isinstance(partitions, (str, bytes)):
            raise ValueError('partitions must be tensor blocks, not a string')
        try:
            partitions = tuple(partitions)
        except TypeError:
            raise ValueError('partitions must be iterable') from None
    if not partitions:
        raise ValueError('at least one feature partition is required')

    if feature_ids is not None:
        feature_ids = _per_block_labels(feature_ids, len(partitions), 'feature')
    if sample_ids is not None:
        sample_ids = _per_block_labels(sample_ids, len(partitions), 'sample')

    blocks = []
    for index, entry in enumerate(partitions):
        block_ids = feature_ids[index] if feature_ids is not None else None
        block_samples = sample_ids[index] if sample_ids is not None else None
        blocks.append(_entry(entry, block_ids, block_samples))
    return tuple(blocks)


def _per_block_labels(labels, count, what):
    """Distinguish flat shared labels from per-block label lists."""
    labels = _label_sequence(labels, what)
    if count == 1:
        return (labels,)
    if all(_is_label_list(item) for item in labels):
        if len(labels) != count:
            raise ValueError(f'per-block {what} labels are required for {count} partitions')
        return labels
    # A flat list of scalar labels is shared by every block.
    return (labels,) * count


def sample_order(blocks, order=None):
    """The canonical sample order: ``order`` when given, else first block's labels.

    Every block must cover exactly the same set of samples.
    """
    if order is not None:
        order = checked_labels(order, len(_label_sequence(order, 'sample')), 'sample')
    else:
        order = blocks[0].sample_ids
    expected = set(order)
    for block in blocks:
        if len(block.sample_ids) != len(order) or set(block.sample_ids) != expected:
            raise ValueError('every feature partition must cover the same samples')
    return tuple(order)


def feature_union(blocks):
    """Union feature labels, rejecting a feature held more than once."""
    seen = set()
    union = []
    for block in blocks:
        for feature in block.feature_ids:
            if feature in seen:
                raise ValueError(f'feature label {feature!r} appears in more than one partition')
            seen.add(feature)
            union.append(feature)
    return tuple(union)


def canonical_features(features):
    """Order features independently of how they were split between parties.

    The same multiset of feature labels must yield the same order on every
    party, so that the normal equations (and hence the fitted model) are
    identical bit for bit.  Labels are sorted when they are mutually comparable
    and otherwise ordered by a stable type/representation key.
    """
    try:
        return tuple(sorted(features))
    except TypeError:
        return tuple(sorted(features, key=lambda label: (type(label).__name__, repr(label))))


def row_maps(blocks):
    """Map each block's sample labels to row positions."""
    return tuple({sample: row for row, sample in enumerate(block.sample_ids)}
                 for block in blocks)
