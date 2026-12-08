from dataclasses import dataclass

from .coordinates import checked_coordinate, coordinates
from .shape import checked_shape
from .span import occupied_span
from .strides import is_contiguous, row_major


@dataclass(frozen=True, slots=True)
class Layout:
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    offset: int = 0

    def __post_init__(self):
        object.__setattr__(self, 'shape', checked_shape(self.shape))
        object.__setattr__(self, 'strides', tuple(self.strides))
        if (len(self.shape) != len(self.strides) or type(self.offset) is not int
                or any(type(step) is not int for step in self.strides)):
            raise ValueError('invalid layout')

    @classmethod
    def contiguous(cls, shape):
        shape = checked_shape(shape)
        return cls(shape, row_major(shape))

    @property
    def extent(self):
        return occupied_span(self.shape, self.strides, self.offset)

    @property
    def is_contiguous(self):
        return is_contiguous(self.shape, self.strides)

    def address(self, coordinate):
        indices = checked_coordinate(coordinate, self.shape)
        return self.offset + sum(i * step for i, step in zip(indices, self.strides))

    def addresses(self):
        for indices in coordinates(self.shape):
            yield self.offset + sum(i * step for i, step in zip(indices, self.strides))
