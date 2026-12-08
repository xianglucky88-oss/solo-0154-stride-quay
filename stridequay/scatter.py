from math import fsum
from .axis import axis_number
from .coordinates import checked_coordinate, coordinates
from .injectivity import distinct_addresses


def scatter_add(destination, axis, indices, source):
    axis = axis_number(axis, len(destination.shape))
    indices = tuple(checked_coordinate((index,), (destination.shape[axis],))[0] for index in indices)
    expected = destination.shape[:axis] + (len(indices),) + destination.shape[axis + 1:]
    if source.shape != expected or not destination.writable or not distinct_addresses(destination.layout):
        raise ValueError('scatter requires matching source and independent destination')
    buckets = {}
    for coordinate, value in zip(coordinates(expected), source.values()):
        index = coordinate[:axis] + (indices[coordinate[axis]],) + coordinate[axis + 1:]
        address = destination.layout.address(index)
        buckets.setdefault(address, []).append(value)
    updates = {address: fsum((destination.storage.read(address), *group))
               for address, group in buckets.items()}
    for address, value in updates.items():
        destination.storage.write(address, value)
    return destination
