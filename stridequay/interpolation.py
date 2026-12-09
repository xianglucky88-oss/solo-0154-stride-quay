"""Whole-image bilinear sampling with zero padding at the full image border.

Coordinates are continuous (y, x) positions in the image grid. A sample is a
bilinear blend of the four surrounding cells. Any corner that falls outside the
whole image contributes zero (both value and gradient); zero padding therefore
exists only at the image boundary and never at an internal tile boundary.

The engine works on dense row-major ``(height, width, channels)`` buffers so it
can be shared by the tiled workflow without depending on how the field was
partitioned. The backward pass is hand-derived, which keeps every original
field position's gradient identical to whole-image training.
"""
from math import floor

from .coordinates import coordinates
from .creation import tensor


def _check_field(field):
    if len(field.shape) != 3:
        raise ValueError('field must have shape (height, width, channels)')
    height, width, channels = field.shape
    if height < 1 or width < 1 or channels < 1:
        raise ValueError('field dimensions must be positive')
    return height, width, channels


def bilinear_sample(field, points):
    """Sample ``field`` at continuous ``points`` (each an (y, x) tuple).

    Returns a contiguous tensor of shape ``(len(points), channels)``. Out-of-
    range corners read as zero, matching whole-image zero padding.
    """
    height, width, channels = _check_field(field)
    output = []
    for y, x in points:
        base_y, base_x = floor(y), floor(x)
        wy, wx = y - base_y, x - base_x
        weights = ((base_y, base_x, (1.0 - wy) * (1.0 - wx)),
                   (base_y, base_x + 1, (1.0 - wy) * wx),
                   (base_y + 1, base_x, wy * (1.0 - wx)),
                   (base_y + 1, base_x + 1, wy * wx))
        row = []
        for channel in range(channels):
            total = 0.0
            for corner_y, corner_x, weight in weights:
                if 0 <= corner_y < height and 0 <= corner_x < width:
                    total += weight * field.at(corner_y, corner_x, channel)
            row.append(total)
        output.extend(row)
    return tensor((len(points), channels), output)


class BilinearEngine:
    """Forward/backward bilinear sampler over a dense in-memory field.

    ``field`` is a flat row-major list indexed as ``[((y * width) + x) *
    channels + c]``. Gradients accumulate into a buffer with the same layout,
    so callers can later scatter them back onto the originating tiles.
    """

    __slots__ = ('height', 'width', 'channels', 'field', 'gradient')

    def __init__(self, field, height, width, channels):
        if len(field) != height * width * channels:
            raise ValueError('field buffer does not match its shape')
        self.height = height
        self.width = width
        self.channels = channels
        self.field = field
        self.gradient = [0.0] * len(field)

    def sample(self, y, x):
        """Return the blended channel vector for one continuous point."""
        base_y, base_x = floor(y), floor(x)
        wy, wx = y - base_y, x - base_x
        corners = ((base_y, base_x, (1.0 - wy) * (1.0 - wx)),
                   (base_y, base_x + 1, (1.0 - wy) * wx),
                   (base_y + 1, base_x, wy * (1.0 - wx)),
                   (base_y + 1, base_x + 1, wy * wx))
        result = [0.0] * self.channels
        for corner_y, corner_x, weight in corners:
            if 0 <= corner_y < self.height and 0 <= corner_x < self.width:
                start = (corner_y * self.width + corner_x) * self.channels
                for channel in range(self.channels):
                    result[channel] += weight * self.field[start + channel]
        return result

    def backward(self, y, x, grad_output):
        """Accumulate field gradients from one point's output gradient."""
        base_y, base_x = floor(y), floor(x)
        wy, wx = y - base_y, x - base_x
        corners = ((base_y, base_x, (1.0 - wy) * (1.0 - wx)),
                   (base_y, base_x + 1, (1.0 - wy) * wx),
                   (base_y + 1, base_x, wy * (1.0 - wx)),
                   (base_y + 1, base_x + 1, wy * wx))
        for corner_y, corner_x, weight in corners:
            if 0 <= corner_y < self.height and 0 <= corner_x < self.width:
                start = (corner_y * self.width + corner_x) * self.channels
                for channel, grad in enumerate(grad_output):
                    self.gradient[start + channel] += weight * grad

    def gradient_tensor(self):
        """Materialize the accumulated gradient as a (H, W, C) tensor."""
        return tensor((self.height, self.width, self.channels), self.gradient)


def grid_points(height, width):
    """All integer start positions (y, x) of an H x W image in logical order."""
    return [(y, x) for y, x in coordinates((height, width))]
