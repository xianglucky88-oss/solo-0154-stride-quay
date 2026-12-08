from .coordinates import coordinates
from .creation import tensor


def pad(view, widths, *, value=0):
    widths = tuple(tuple(pair) for pair in widths)
    if len(widths) != len(view.shape) or any(len(pair) != 2 or any(type(n) is not int or n < 0 for n in pair) for pair in widths):
        raise ValueError('every axis requires two nonnegative padding widths')
    shape = tuple(low + length + high for length, (low, high) in zip(view.shape, widths))
    output = []
    for index in coordinates(shape):
        source = tuple(i - low for i, (low, _) in zip(index, widths))
        inside = all(0 <= i < length for i, length in zip(source, view.shape))
        output.append(view.at(*source) if inside else value)
    return tensor(shape, output)
