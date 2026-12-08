from itertools import product


def coordinates(shape):
    return product(*(range(n) for n in shape))


def checked_coordinate(coordinate, shape):
    coordinate = tuple(coordinate)
    if len(coordinate) != len(shape):
        raise IndexError('coordinate rank mismatch')
    if any(type(i) is not int or not -n <= i < n for i, n in zip(coordinate, shape)):
        raise IndexError('index out of range')
    return tuple(i % n for i, n in zip(coordinate, shape))
