"""Randomised stress test: many geometry/tile/view/batch combinations.

Every run compares the tiled training path against the independent
whole-image reference for connectivity scores, batch MSE and every
non-zero per-pixel gradient, under the 1e-8 absolute-or-relative rule.
"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mal import mal_connectivity_loss  # noqa: E402
from tests.harness_data import (  # noqa: E402
    close,
    make_features,
    make_grid,
    make_pairs,
    slice_view_grid,
)
from tests.reference import reference_loss  # noqa: E402


def collect_grids(grids):
    out = []
    for grid in grids:
        grads = {}
        for row in range(grid.height):
            for col in range(grid.width):
                block = grid.owner(row, col)
                for channel in range(grid.channels):
                    selector = block._physical_selector(
                        row - block.spec.row0, col - block.spec.col0, channel
                    )
                    value = block.gradient.storage.read(
                        block.gradient.layout.address(selector)
                    )
                    if value != 0.0:
                        grads[(row, col, channel)] = value
        out.append(grads)
    return out


class StressInvarianceTests(unittest.TestCase):
    def test_randomised_configurations(self):
        rng = random.Random(7777)
        perms = [(0, 1, 2), (2, 0, 1), (0, 2, 1), (2, 1, 0)]
        for trial in range(24):
            h = rng.randrange(2, 9)
            w = rng.randrange(2, 9)
            c = rng.randrange(1, 5)
            batch = rng.randrange(1, 4)
            tile_h = rng.randrange(1, h + 1)
            tile_w = rng.randrange(1, w + 1)
            perm = perms[rng.randrange(len(perms))]
            shuffled = rng.random() < 0.5
            use_sliced = rng.random() < 0.3

            images = [
                make_features(h, w, c, seed=10_000 + trial * 10 + b)
                for b in range(batch)
            ]
            pair_batches = [
                make_pairs(
                    h, w, rng.randrange(1, 12),
                    seed=20_000 + trial * 10 + b,
                    include_identical=rng.random() < 0.5,
                )
                for b in range(batch)
            ]

            def builder(features):
                if use_sliced:
                    return slice_view_grid(features, tile_h, tile_w)
                return make_grid(
                    features, tile_h, tile_w,
                    perm=perm, shuffled=shuffled, seed=trial,
                )

            grids = [builder(image) for image in images]
            output = mal_connectivity_loss(grids, pair_batches)
            ref_loss, ref_pairs, ref_grad = reference_loss(images, pair_batches)

            with self.subTest(trial=trial, geometry=(h, w, c),
                              tile=(tile_h, tile_w), perm=perm,
                              shuffled=shuffled, sliced=use_sliced):
                self.assertTrue(close(output.loss, ref_loss))
                self.assertEqual(len(output.pairs), len(ref_pairs))
                for record, (ref_conn, ref_key) in zip(output.pairs, ref_pairs):
                    self.assertTrue(close(record.connectivity, ref_conn))
                    self.assertEqual(record.bottleneck_key, ref_key)
                tiled_grads = collect_grids(grids)
                for image_index in range(batch):
                    self.assertEqual(
                        set(tiled_grads[image_index]), set(ref_grad[image_index])
                    )
                    for cell, expected in ref_grad[image_index].items():
                        self.assertTrue(
                            close(tiled_grads[image_index][cell], expected)
                        )

    def test_repeated_backward_matches_scaled_single_backward(self):
        # Accumulation contract: k identical passes equal one pass times k.
        h, w, c = 5, 6, 3
        features = make_features(h, w, c, seed=808)
        pairs = make_pairs(h, w, 10, seed=818)
        grid_once = make_grid(features, tile_h=2, tile_w=3, perm=(2, 0, 1))
        mal_connectivity_loss([grid_once], [pairs])
        once = collect_grids([grid_once])[0]

        grid_multi = make_grid(features, tile_h=2, tile_w=3, perm=(2, 0, 1))
        for _ in range(5):
            mal_connectivity_loss([grid_multi], [pairs])
        multi = collect_grids([grid_multi])[0]
        self.assertEqual(set(once), set(multi))
        for cell, value in once.items():
            self.assertTrue(close(multi[cell], 5.0 * value))


if __name__ == "__main__":
    unittest.main(verbosity=2)
