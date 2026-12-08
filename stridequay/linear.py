from operator import add
from .elementwise import map_binary
from .matmul import matmul


def linear(inputs, weights, bias=None):
    logits = matmul(inputs, weights)
    if bias is None:
        return logits
    if bias.shape != (logits.shape[-1],):
        raise ValueError('bias must match output channels')
    return map_binary(add, logits, bias)
