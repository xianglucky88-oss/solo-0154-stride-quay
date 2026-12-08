from math import fsum
from .axis import axis_number
from .coordinates import coordinates
from .creation import tensor


def sum_axis(view, axis=None, *, keepdims=False):
    if axis is None:
        return tensor((1,) * len(view.shape) if keepdims else (), (fsum(view.values()),))
    axis = axis_number(axis, len(view.shape))
    outer = view.shape[:axis] + view.shape[axis + 1:]
    values = []
    for i in coordinates(outer):
        values.append(fsum(view.at(*i[:axis], j, *i[axis:]) for j in range(view.shape[axis])))
    shape = view.shape[:axis] + (1,) + view.shape[axis + 1:] if keepdims else outer
    return tensor(shape, values)
