from .creation import tensor


def materialize(view):
    return tensor(view.shape, view.values())
