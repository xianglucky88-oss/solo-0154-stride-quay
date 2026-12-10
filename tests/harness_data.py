"""Shared fixtures and tolerance helpers for the MAL acceptance harness."""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stridequay import Layout, Storage, Tensor, select  # noqa: E402

from mal import (  # noqa: E402
    BlockSpec,
    FeatureBlock,
    TiledFeatureGrid,
)

TOL = 1e-8


def close(a, b, tol=TOL):
    """Pass when *either* the absolute or relative error is within tol."""
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return False
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol)


def make_features(height, width, channels, seed):
    rng = random.Random(seed)
    # Values in a moderate range so inner products and MSE stay well behaved.
    return [
        [[rng.uniform(-1.0, 1.0) for _ in range(channels)] for _ in range(width)]
        for _ in range(height)
    ]


def make_pairs(height, width, count, seed, *, include_identical=False):
    rng = random.Random(seed)
    pairs = []
    for _ in range(count):
        a = (rng.randrange(height), rng.randrange(width))
        b = (rng.randrange(height), rng.randrange(width))
        label = rng.randrange(2)
        pairs.append((a, b, label))
    if include_identical:
        for _ in range(2):
            p = (rng.randrange(height), rng.randrange(width))
            pairs.append((p, p, 1))
    return pairs


def make_grid(features, tile_h, tile_w, *, perm=(0, 1, 2), shuffled=False,
              channels_first_storage=False, seed=0):
    """Build a tiled grid from whole-image features (test side convenience)."""
    height, width, channels = len(features), len(features[0]), len(features[0][0])
    specs = []
    for r0 in range(0, height, tile_h):
        for c0 in range(0, width, tile_w):
            specs.append(
                BlockSpec(r0, min(r0 + tile_h, height),
                          c0, min(c0 + tile_w, width))
            )
    if shuffled:
        rng = random.Random(seed)
        rng.shuffle(specs)

    blocks = []
    for spec in specs:
        bh, bw = spec.shape_hw
        values = []
        # Default physical order: logical (h, w, c).
        for lr in range(bh):
            for lc in range(bw):
                for channel in range(channels):
                    values.append(
                        features[spec.row0 + lr][spec.col0 + lc][channel]
                    )
        if perm == (0, 1, 2):
            view = Tensor(
                Storage(values),
                Layout((bh, bw, channels),
                       (bw * channels, channels, 1)),
            )
        else:
            # Build a contiguous logical tensor, then expose it under a
            # permuted physical layout by writing into a permutation-shaped
            # storage via explicit cell writes (no full-image tensor here:
            # storage only covers this one tile).
            perm_shape = [0, 0, 0]
            for logical, physical in enumerate(perm):
                perm_shape[physical] = (bh, bw, channels)[logical]
            perm_shape = tuple(perm_shape)
            perm_strides = [0, 0, 0]
            running = 1
            for physical in (2, 1, 0):
                perm_strides[physical] = running
                running *= perm_shape[physical]
            storage = Storage([0.0] * (bh * bw * channels))
            view = Tensor(storage, Layout(perm_shape, tuple(perm_strides)))
            for lr in range(bh):
                for lc in range(bw):
                    for channel in range(channels):
                        physical_coord = [0, 0, 0]
                        for logical, physical in enumerate(perm):
                            physical_coord[physical] = (lr, lc, channel)[logical]
                        address = view.layout.address(tuple(physical_coord))
                        storage.write(
                            address,
                            features[spec.row0 + lr][spec.col0 + lc][channel],
                        )
        block = FeatureBlock(spec, view, axis_perm=perm)
        blocks.append(block)
    return TiledFeatureGrid(height, width, channels, blocks)


def clone_grid(features, **kwargs):
    return make_grid(features, **kwargs)


def slice_view_grid(features, tile_h, tile_w, seed=1):
    """Tiles exposed as sliced (possibly non-contiguous) views of per-row
    storages, exercising arbitrary strides instead of fresh allocations."""
    height, width, channels = len(features), len(features[0]), len(features[0][0])
    blocks = []
    for r0 in range(0, height, tile_h):
        r1 = min(r0 + tile_h, height)
        # One storage per tile row-band, wider than any single tile, so the
        # column slices are genuine offset views.
        band_values = []
        for r in range(r0, r1):
            band_values.extend(
                features[r][c][channel]
                for c in range(width)
                for channel in range(channels)
            )
        band = Tensor(
            Storage(band_values),
            Layout((r1 - r0, width, channels), (width * channels, channels, 1)),
        )
        for c0 in range(0, width, tile_w):
            c1 = min(c0 + tile_w, width)
            view = select(band, slice(None), slice(c0, c1), slice(None))
            blocks.append(
                FeatureBlock(
                    BlockSpec(r0, r1, c0, c1),
                    view,
                )
            )
    return TiledFeatureGrid(height, width, channels, blocks)
