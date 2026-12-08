from math import exp, fsum, isfinite

from .axis import axis_number
from .coordinates import coordinates
from .creation import tensor
from .layout import Layout
from .shape import size


def softmax(view, axis=-1):
    axis = axis_number(axis, len(view.shape))
    outer = view.shape[:axis] + view.shape[axis + 1:]
    values = [0.0] * size(view.shape)
    layout = Layout.contiguous(view.shape)
    for index in coordinates(outer):
        indices = [index[:axis] + (k,) + index[axis:] for k in range(view.shape[axis])]
        line = [view.at(*address) for address in indices]
        if not line:
            continue
        if not all(map(isfinite, line)):
            raise ValueError('softmax requires finite values')
        maximum = max(line)
        numerators = [exp(value - maximum) for value in line]
        denominator = fsum(numerators)
        for address, numerator in zip(indices, numerators):
            values[layout.address(address)] = numerator / denominator
    return tensor(view.shape, values)
