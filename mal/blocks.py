"""Tiled feature storage.

Each :class:`FeatureBlock` keeps its own feature tensor and its position in
the original image.  Features are never rebuilt into a full-image tensor:
seam endpoints are reached through read-only single-pixel views of the block
that owns the coordinate.
"""
from dataclasses import dataclass

from stridequay import Storage, Tensor, Layout, select

from .geometry import pixel_id


class FullImageReconstructionError(RuntimeError):
    """Raised when code asks for a materialised whole-image feature tensor."""


@dataclass(frozen=True, slots=True)
class BlockSpec:
    """Original-image rectangle ``[row0, row1) x [col0, col1)`` of a tile."""

    row0: int
    row1: int
    col0: int
    col1: int

    def contains(self, row, col):
        return self.row0 <= row < self.row1 and self.col0 <= col < self.col1

    @property
    def shape_hw(self):
        return self.row1 - self.row0, self.col1 - self.col0


class FeatureBlock:
    """A tile of per-pixel feature vectors.

    ``feature`` is a :class:`stridequay.Tensor` whose logical axes are always
    ordered ``(height, width, channels)`` regardless of the physical layout of
    its storage.  Arbitrary physical layouts (transposed, sliced,
    non-contiguous views) are supported through ``axis_perm`` which maps each
    logical axis (H, W, C) to its physical axis.  The tensor retains its
    original storage; nothing is copied or re-laid-out.
    """

    __slots__ = ("spec", "feature", "axis_perm", "_grad")

    def __init__(self, spec, feature, *, axis_perm=(0, 1, 2)):
        if len(feature.shape) != 3:
            raise ValueError("feature block must be a rank-3 (H, W, C) view")
        self.spec = spec
        self.feature = feature
        self.axis_perm = tuple(axis_perm)
        if sorted(self.axis_perm) != [0, 1, 2]:
            raise ValueError("axis_perm must be a permutation of (0, 1, 2)")
        bh, bw = spec.shape_hw
        logical_extent = [0, 0, 0]
        for logical, physical in enumerate(self.axis_perm):
            logical_extent[logical] = feature.shape[physical]
        if tuple(logical_extent[:2]) != (bh, bw):
            raise ValueError(
                f"block view extent {tuple(logical_extent[:2])} does not match "
                f"spec {bh}x{bw}"
            )
        # Gradient storage mirrors the feature view exactly (same layout, a
        # separate storage), so every physical cell receives its own update.
        self._grad = Tensor(
            Storage([0.0] * len(feature.storage)),
            Layout(feature.layout.shape, feature.layout.strides, feature.layout.offset),
            writable=True,
        )

    @property
    def channels(self):
        # axis_perm maps logical axis -> physical axis, so the channel axis
        # (logical 2) lives at physical axis axis_perm[2].
        return self.feature.shape[self.axis_perm[2]]

    @property
    def gradient(self):
        return self._grad

    def zero_grad(self):
        for address in self._grad.layout.addresses():
            self._grad.storage.write(address, 0.0)

    def _physical_selector(self, local_row, local_col, channel):
        selectors = [slice(None)] * 3
        for logical, physical in enumerate(self.axis_perm):
            if logical == 0:
                selectors[physical] = local_row
            elif logical == 1:
                selectors[physical] = local_col
            else:
                selectors[physical] = channel
        return tuple(selectors)

    def feature_at(self, row, col, channel):
        """Read one feature channel at an original-image coordinate."""
        if not self.spec.contains(row, col):
            raise IndexError(f"pixel ({row}, {col}) is not owned by {self.spec}")
        selector = self._physical_selector(row - self.spec.row0, col - self.spec.col0, channel)
        return self.feature.at(*selector)

    def seam_view(self, row, col):
        """Read-only view of the whole feature vector at an original pixel.

        Used to score edges that cross a tile seam.  The returned view shares
        the original storage but is not writable, so seam endpoints can be
        read without ever materialising the full image.
        """
        if not self.spec.contains(row, col):
            raise IndexError(f"pixel ({row}, {col}) is not owned by {self.spec}")
        selectors = [slice(None)] * 3
        for logical, physical in enumerate(self.axis_perm):
            if logical == 0:
                selectors[physical] = row - self.spec.row0
            elif logical == 1:
                selectors[physical] = col - self.spec.col0
            else:
                selectors[physical] = slice(None)
        view = select(self.feature, *selectors)
        return view.with_layout(view.layout, writable=False)

    def add_feature_grad(self, row, col, channel, value):
        """Accumulate a gradient on one feature cell (repeated adds count)."""
        selector = self._physical_selector(row - self.spec.row0, col - self.spec.col0, channel)
        address = self._grad.layout.address(selector)
        self._grad.storage.write(address, self._grad.storage.read(address) + value)


class TiledFeatureGrid:
    """All feature tiles of one image, plus an original-coordinate index."""

    __slots__ = ("height", "width", "channels", "blocks", "_owner")

    def __init__(self, height, width, channels, blocks):
        self.height = height
        self.width = width
        self.channels = channels
        self.blocks = list(blocks)
        coverage = {}
        for block in self.blocks:
            if block.channels != channels:
                raise ValueError("all blocks must expose the same channel count")
            for row in range(block.spec.row0, block.spec.row1):
                for col in range(block.spec.col0, block.spec.col1):
                    pid = pixel_id(height, width, row, col)
                    if pid in coverage:
                        raise ValueError(
                            f"pixel ({row}, {col}) is owned by more than one block"
                        )
                    coverage[pid] = block
        if len(coverage) != height * width:
            raise ValueError("blocks do not cover every image pixel exactly once")
        self._owner = coverage

    def owner(self, row, col):
        return self._owner[pixel_id(self.height, self.width, row, col)]

    def zero_grad(self):
        for block in self.blocks:
            block.zero_grad()

    def reassemble(self):
        """Deliberately unavailable: rebuilding the whole feature tensor is
        forbidden during training.  Edge scores must be computed per tile."""
        raise FullImageReconstructionError(
            "full-image feature reconstruction is forbidden; use per-block "
            "views and seam_view() for seam endpoints"
        )

    def seam_cuts(self):
        """Row/column split positions implied by the block boundaries."""
        row_cuts = sorted(
            {block.spec.row0 for block in self.blocks if block.spec.row0 != 0}
            | {block.spec.row1 for block in self.blocks if block.spec.row1 != self.height}
        )
        col_cuts = sorted(
            {block.spec.col0 for block in self.blocks if block.spec.col0 != 0}
            | {block.spec.col1 for block in self.blocks if block.spec.col1 != self.width}
        )
        return row_cuts, col_cuts
