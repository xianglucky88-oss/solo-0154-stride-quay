from math import prod


def checked_shape(dimensions):
    dimensions = tuple(dimensions)
    if any(type(n) is not int or n < 0 for n in dimensions):
        raise ValueError('shape dimensions must be nonnegative integers')
    return dimensions


def size(shape):
    return prod(shape)
