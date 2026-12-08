def occupied_span(shape, strides, offset):
    """Inclusive address extent, or None for a view with no elements."""
    if 0 in shape:
        return None
    minimum = maximum = offset
    for n, stride in zip(shape, strides):
        displacement = (n - 1) * stride
        minimum += min(0, displacement)
        maximum += max(0, displacement)
    return minimum, maximum
