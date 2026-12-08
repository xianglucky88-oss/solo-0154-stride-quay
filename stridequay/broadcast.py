from itertools import zip_longest

from .layout import Layout
from .shape import checked_shape


def common_shape(*shapes):
    result = []
    for axis_sizes in zip_longest(*(reversed(shape) for shape in shapes), fillvalue=1):
        nontrivial = set(axis_sizes) - {1}
        if len(nontrivial) > 1:
            raise ValueError('incompatible broadcast shapes')
        result.append(next(iter(nontrivial), 1))
    return tuple(reversed(result))


def broadcast(view, shape):
    shape = checked_shape(shape)
    if common_shape(view.shape, shape) != shape:
        raise ValueError('view cannot broadcast to requested shape')
    leading = len(shape) - len(view.shape)
    padded = (1,) * leading + view.shape
    strides = (0,) * leading + view.layout.strides
    repeats = any(old == 1 and new > 1 for old, new in zip(padded, shape))
    expanded = tuple(step if old == new else 0 for old, new, step in zip(padded, shape, strides))
    return view.with_layout(Layout(shape, expanded, view.layout.offset), writable=not repeats)
