def row_major(shape):
    strides = []
    step = 1
    for dimension in reversed(shape):
        strides.append(step)
        step *= dimension
    return tuple(reversed(strides))


def is_contiguous(shape, strides):
    if 0 in shape:
        return True
    return all(n == 1 or actual == expected
               for n, actual, expected in zip(shape, strides, row_major(shape)))
