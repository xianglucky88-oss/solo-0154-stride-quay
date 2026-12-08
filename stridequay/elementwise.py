from .broadcast import broadcast, common_shape
from .creation import tensor
from .writes import write_values


def map_binary(operation, left, right, *, out=None):
    shape = common_shape(left.shape, right.shape)
    if out is not None and out.shape != shape:
        raise ValueError('output shape mismatch')
    a, b = broadcast(left, shape), broadcast(right, shape)
    values = tuple(operation(x, y) for x, y in zip(a.values(), b.values()))
    if out is None:
        return tensor(shape, values)
    write_values(out, values)
    return out
