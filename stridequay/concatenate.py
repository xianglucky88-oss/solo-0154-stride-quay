from bisect import bisect_right
from itertools import accumulate

from .axis import axis_number
from .coordinates import coordinates
from .creation import tensor


def concatenate(views, axis):
    views = tuple(views)
    if not views:
        raise ValueError('concatenation requires at least one tensor')
    first = views[0].shape
    axis = axis_number(axis, len(first))
    if any(len(v.shape) != len(first) or v.shape[:axis] != first[:axis]
           or v.shape[axis + 1:] != first[axis + 1:] for v in views):
        raise ValueError('nonconcatenated axes mismatch')
    offsets = tuple(accumulate((v.shape[axis] for v in views), initial=0))
    shape = first[:axis] + (offsets[-1],) + first[axis + 1:]
    values = []
    for coordinate in coordinates(shape):
        axis_index = coordinate[axis]
        target = bisect_right(offsets, axis_index) - 1
        local = axis_index - offsets[target]
        values.append(views[target].at(*coordinate[:axis], local, *coordinate[axis + 1:]))
    return tensor(shape, values)
