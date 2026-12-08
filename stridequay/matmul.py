from math import fsum
from .broadcast import broadcast, common_shape
from .coordinates import coordinates
from .creation import tensor


def matmul(left, right):
    if min(len(left.shape), len(right.shape)) < 2 or left.shape[-1] != right.shape[-2]:
        raise ValueError('matmul requires compatible matrix axes')
    rows, shared = left.shape[-2:]
    _, cols = right.shape[-2:]
    batch = common_shape(left.shape[:-2], right.shape[:-2])
    a = broadcast(left, batch + (rows, shared))
    b = broadcast(right, batch + (shared, cols))
    values = (fsum(a.at(*i, row, k) * b.at(*i, k, col) for k in range(shared))
              for i in coordinates(batch) for row in range(rows) for col in range(cols))
    return tensor(batch + (rows, cols), values)
