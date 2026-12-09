"""Original-position slices of a one-dimensional record.

A shard keeps its samples in its own tensor storage.  ``start`` records the
original sample position of its first element, so slices of one record can be
described without concatenating them.
"""
from dataclasses import dataclass

from .view import Tensor


@dataclass(frozen=True, slots=True)
class Shard:
    """A slice of a record whose first sample sits at original position ``start``."""

    start: int
    view: Tensor

    def __post_init__(self):
        if type(self.start) is not int or self.start < 0:
            raise ValueError('a shard start must be a nonnegative integer')
        if not isinstance(self.view, Tensor) or len(self.view.shape) != 1:
            raise ValueError('a shard view must be a one-dimensional tensor')

    @property
    def stop(self):
        """Original position one past the shard's last sample."""
        return self.start + self.view.shape[0]

    def values(self):
        return self.view.values()


def _is_pair(item):
    return (isinstance(item, (tuple, list)) and len(item) == 2
            and type(item[0]) is int and isinstance(item[1], Tensor))


def as_shards(signal, *, name='signal'):
    """Normalize one end into a non-overlapping tuple of :class:`Shard`.

    ``signal`` may be a single tensor starting at original position zero, one
    shard, a ``(start, view)`` pair, or a sequence of those.  Slices of one end
    must not overlap: every original position has a single home in its end.
    """
    if isinstance(signal, Tensor):
        pieces = (Shard(0, signal),)
    elif isinstance(signal, Shard):
        pieces = (signal,)
    elif _is_pair(signal):
        pieces = (Shard(*signal),)
    elif isinstance(signal, (tuple, list)):
        pieces = []
        for item in signal:
            if isinstance(item, Shard):
                pieces.append(item)
            elif _is_pair(item):
                pieces.append(Shard(*item))
            else:
                raise ValueError(f'{name} slices must pair an original start with a tensor')
        pieces = tuple(pieces)
    else:
        raise ValueError(f'{name} must be a tensor or a sequence of (start, view) slices')
    if not pieces:
        raise ValueError(f'{name} requires at least one slice')
    ordered = tuple(sorted(pieces, key=lambda piece: piece.start))
    stop = None
    for piece in ordered:
        if stop is not None and piece.start < stop:
            raise ValueError(f'{name} slices overlap at original position {piece.start}')
        stop = piece.stop
    return ordered
