from .axis import axis_number
from .layout import Layout


def permute(view, axes):
    rank = len(view.shape)
    axes = tuple(axis_number(axis, rank) for axis in axes)
    if len(axes) != rank or len(set(axes)) != rank:
        raise ValueError('expected a permutation of all axes')
    layout = view.layout
    return view.with_layout(Layout(tuple(layout.shape[i] for i in axes),
                                   tuple(layout.strides[i] for i in axes), layout.offset))
