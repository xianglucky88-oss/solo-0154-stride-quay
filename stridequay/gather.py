from .axis import axis_number
from .coordinates import checked_coordinate, coordinates
from .creation import tensor


def gather(view, axis, indices):
    axis = axis_number(axis, len(view.shape))
    indices = tuple(checked_coordinate((index,), (view.shape[axis],))[0] for index in indices)
    shape = view.shape[:axis] + (len(indices),) + view.shape[axis + 1:]
    return tensor(shape, (view.at(*coord[:axis], indices[coord[axis]], *coord[axis + 1:])
                          for coord in coordinates(shape)))
