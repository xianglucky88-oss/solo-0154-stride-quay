"""Assemble displacement-field tiles back into a whole-image field.

Tiles are ordinary :class:`~stridequay.view.Tensor` views that stay owned by
their originating end. A :class:`Tile` only records where a view belongs inside
the full image. Assembling never mutates the tiles: it reads their start-of-call
values into a dense field buffer and, in parallel, remembers the tile storage
address behind every whole-image element.

The address map is what makes the partitioning transparent to the loss. The
round-trip computation runs on the reassembled whole image, and every gradient
is scattered back through the map to the exact original tile position, so
changing the tiling (including overlapping windows) changes neither the value
nor the per-position gradient compared with whole-image training.
"""
from dataclasses import dataclass

from .coordinates import coordinates
from .creation import tensor
from .view import Tensor


@dataclass(frozen=True, slots=True)
class Tile:
    """A field view placed at ``(row, column)`` of the full image."""

    view: Tensor
    row: int
    column: int

    def __post_init__(self):
        if not isinstance(self.view, Tensor):
            raise ValueError('tile content must be a Tensor')
        if type(self.row) is not int or type(self.column) is not int:
            raise ValueError('tile origin must be integer')
        if self.row < 0 or self.column < 0:
            raise ValueError('tile origin must be nonnegative')
        if len(self.view.shape) != 3:
            raise ValueError('tile view must have shape (height, width, channels)')


def _normalize_tiles(tiles):
    normalized = []
    for tile in tiles:
        if isinstance(tile, Tile):
            normalized.append(tile)
        else:
            view, row, column = tile
            normalized.append(Tile(view, row, column))
    if not normalized:
        raise ValueError('at least one tile is required')
    channels = normalized[0].view.shape[2]
    for tile in normalized:
        if tile.view.shape[2] != channels:
            raise ValueError('all tiles must share the channel count')
    return normalized


class AssembledField:
    """A dense field plus the reverse map to its source tile addresses.

    ``field`` and ``sources`` are parallel flat lists, one entry per element in
    row-major ``(height, width, channels)`` order. Each source is a
    ``(storage index, storage address)`` pair.
    """

    __slots__ = ('shape', 'field', 'sources', 'storages')

    def __init__(self, shape, field, sources, storages):
        self.shape = shape
        self.field = field
        self.sources = sources
        self.storages = storages


def assemble_tiles(tiles, image_shape):
    """Reassemble field tiles into a dense whole-image buffer.

    ``image_shape`` is ``(height, width, channels)``. Overlapping tiles must
    agree on every shared element; a mismatch is rejected. The returned object
    holds:

    * ``field`` -- flat row-major float list of the whole image;
    * ``sources`` -- parallel list of ``(storage index, address)`` pairs;
    * ``storages`` -- tuple of the distinct storages backing the tiles.

    Tiles that together do not cover the full image are rejected, because a
    round-trip starting point would otherwise have no defined reference value.
    """
    if (len(image_shape) != 3 or any(type(n) is not int or n < 1 for n in image_shape)):
        raise ValueError('image_shape must be (height, width, channels), all positive integers')
    height, width, channels = image_shape
    tiles = _normalize_tiles(tiles)

    storage_index = {}
    storages = []
    for tile in tiles:
        storage = tile.view.storage
        if id(storage) not in storage_index:
            storage_index[id(storage)] = len(storages)
            storages.append(storage)

    element_count = height * width * channels
    field = [0.0] * element_count
    # Parallel to field: (storage index, storage address), or None until covered.
    sources = [None] * element_count

    for tile in tiles:
        view = tile.view
        tile_h, tile_w, tile_c = view.shape
        if tile_c != channels:
            raise ValueError('tile channel count does not match the image')
        if tile.row + tile_h > height or tile.column + tile_w > width:
            raise ValueError('tile extends outside the assembled image')
        source_id = storage_index[id(view.storage)]
        for ty, tx, channel in coordinates(view.shape):
            gy = tile.row + ty
            gx = tile.column + tx
            slot = (gy * width + gx) * channels + channel
            address = view.layout.address((ty, tx, channel))
            value = view.storage.read(address)
            previous = sources[slot]
            if previous is None:
                sources[slot] = (source_id, address)
                field[slot] = value
            else:
                prior_storage, prior_address = previous
                if prior_storage != source_id or prior_address != address:
                    if field[slot] != value:
                        raise ValueError('overlapping tiles disagree on a shared element')
                # Same physical element or an identical value: coverage stands.

    if any(source is None for source in sources):
        raise ValueError('tiles do not cover the whole image')

    return AssembledField((height, width, channels), field, sources, tuple(storages))


def scatter_gradient(assembled, gradient, tile_views):
    """Scatter a whole-image gradient back onto each originating tile.

    ``gradient`` is a flat buffer matching ``assembled.field``. Returns a dict
    keyed by tile view, holding gradient tensors in that view's logical order.
    Multiple whole-image elements mapping onto one physical tile element
    accumulate, which is exactly what overlapping windows require.
    """
    logical_index = {}
    buffers = {}
    for view in tile_views:
        # Map every storage address the view touches to its logical ordinal, so
        # non-contiguous (transposed/strided) tile views are handled identically.
        ordered_addresses = tuple(view.layout.addresses())
        logical_index[id(view.storage)] = {
            address: index for index, address in enumerate(ordered_addresses)}
        buffers[id(view)] = [0.0] * len(ordered_addresses)
    view_by_storage = {id(view.storage): view for view in tile_views}

    for slot, (storage_id, address) in enumerate(assembled.sources):
        storage = assembled.storages[storage_id]
        view = view_by_storage[id(storage)]
        ordinal = logical_index[id(storage)][address]
        buffers[id(view)][ordinal] += gradient[slot]

    return {view: tensor(view.shape, buffers[id(view)]) for view in tile_views}
