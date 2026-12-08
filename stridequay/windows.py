from .axis import axis_number
from .layout import Layout


def windows(view, axis, width, *, step=1):
    axis = axis_number(axis, len(view.shape))
    if type(width) is not int or type(step) is not int or min(width, step) < 1:
        raise ValueError('width and step must be positive integers')
    shape = list(view.shape)
    shape[axis] = max(0, 1 + (shape[axis] - width) // step)
    shape.append(width)
    strides = list(view.layout.strides)
    strides.append(strides[axis])
    strides[axis] *= step
    return view.with_layout(Layout(tuple(shape), tuple(strides), view.layout.offset),
                            writable=shape[axis] <= 1 or step >= width)
