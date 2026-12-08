from .coordinates import checked_coordinate
from .layout import Layout
from .selector import expand_selectors


def select(view, *selectors):
    selectors = expand_selectors(selectors, len(view.shape))
    shape, strides = [], []
    offset = view.layout.offset
    dimensions = iter(zip(view.shape, view.layout.strides))
    for item in selectors:
        if item is None:
            shape.append(1)
            strides.append(0)
            continue
        length, stride = next(dimensions)
        if isinstance(item, slice):
            start, end, step = item.indices(length)
            extent = len(range(start, end, step))
            shape.append(extent)
            strides.append(stride * step)
            if extent:
                offset += stride * start
        else:
            index, = checked_coordinate((item,), (length,))
            offset += index * stride
    return view.with_layout(Layout(tuple(shape), tuple(strides), offset))
