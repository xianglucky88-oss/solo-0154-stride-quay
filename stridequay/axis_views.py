from .axis import axis_number
from .slicing import select


def slabs(view, axis):
    axis = axis_number(axis, len(view.shape))
    prefix = (slice(None),) * axis
    return tuple(select(view, *prefix, index) for index in range(view.shape[axis]))
