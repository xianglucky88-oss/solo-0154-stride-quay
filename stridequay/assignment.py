from .broadcast import broadcast
from .writes import write_values


def assign(destination, source):
    source = broadcast(source, destination.shape)
    write_values(destination, source.values())
    return destination
