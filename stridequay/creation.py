from .layout import Layout
from .shape import size
from .storage import Storage
from .view import Tensor


def tensor(shape, values):
    layout = Layout.contiguous(shape)
    storage = Storage(values)
    if len(storage) != size(layout.shape):
        raise ValueError('value count does not match shape')
    return Tensor(storage, layout)
