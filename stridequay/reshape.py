from .creation import tensor
from .layout import Layout
from .shape import checked_shape, size
from .strides import row_major


def reshape(view, shape, *, allow_copy=False):
    shape = checked_shape(shape)
    if size(view.shape) != size(shape):
        raise ValueError('reshape changes element count')
    if shape == view.shape:
        return view
    if view.layout.is_contiguous:
        return view.with_layout(Layout(shape, row_major(shape), view.layout.offset))
    if allow_copy:
        return tensor(shape, view.values())
    raise ValueError('noncontiguous reshape requires a copy')
