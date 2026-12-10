"""Layered acceptance tests for tiled Maximin Affinity Learning.

The checks are ordered so a regression is attributed to the earliest stage
at which it can appear:

  L0  seam edges exist and are scored identically to a direct inner product
  L1  the block-delivered graph equals the whole-image graph (every edge,
      scores and deterministic equal-score ordering)
  L2  whole-image maximin connectivity and batch MSE match the reference
  L3  per-pixel gradients return to the correct feature blocks, including
      repeated contributions from one pixel, across tilings / orders / views

Additional suites cover the no-reconstruction rule, coordinate traceability
and a short actual training run.
"""
import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mal import (  # noqa: E402
    FullImageReconstructionError,
    all_edge_keys,
    edge_endpoints,
    is_seam,
    mal_connectivity_loss,
    pixel_id,
    score_edges,
)
from tests.harness_data import (  # noqa: E402
    close,
    make_features,
    make_grid,
    make_pairs,
    slice_view_grid,
)
from tests.reference import full_image_features, reference_loss  # noqa: E402


def _expected_edge_scores(features, height, width, channels):
    expected = {}
    for key in all_edge_keys(height, width):
        (r0, c0), (r1, c1) = edge_endpoints(height, width, key)
        expected[key] = math.fsum(
            features[r0][c0][k] * features[r1][c1][k] for k in range(channels)
        )
    return expected


class Layer0SeamTests(unittest.TestCase):
    """L0: deviation is first localised at a tile seam."""

    def setUp(self):
        self.h, self.w, self.c = 6, 8, 4
        self.features = make_features(self.h, self.w, self.c, seed=101)
        self.grid = make_grid(self.features, tile_h=2, tile_w=3)
        self.row_cuts, self.col_cuts = self.grid.seam_cuts()

    def test_seam_edges_are_present_and_flagged(self):
        scored = score_edges(self.grid)
        keys = [edge.key for edge in scored]
        self.assertEqual(keys, all_edge_keys(self.h, self.w))
        seam_edges = [edge for edge in scored if edge.crosses_seam]
        expected_seam = [
            key for key in keys if is_seam(key, self.row_cuts, self.col_cuts)
        ]
        self.assertEqual(
            sorted(edge.key for edge in seam_edges), sorted(expected_seam)
        )
        # Both orientations cross seams in this tiling.
        self.assertTrue(any(key[2] == 0 for key in expected_seam))
        self.assertTrue(any(key[2] == 1 for key in expected_seam))

    def test_seam_scores_equal_direct_inner_products(self):
        expected = _expected_edge_scores(
            self.features, self.h, self.w, self.c
        )
        for edge in score_edges(self.grid):
            self.assertTrue(
                close(edge.score, expected[edge.key]),
                f"seam score mismatch at {edge.key}",
            )

    def test_seam_views_are_read_only(self):
        edge = next(
            edge for edge in score_edges(self.grid) if edge.crosses_seam
        )
        (r0, c0), _ = edge.endpoints
        view = self.grid.owner(r0, c0).seam_view(r0, c0)
        self.assertFalse(view.writable)


class Layer1GraphEquivalenceTests(unittest.TestCase):
    """L1: the tiled graph is the whole-image graph under every layout."""

    LAYOUTS = [
        dict(tile_h=6, tile_w=8),                 # single tile
        dict(tile_h=2, tile_w=3),                 # regular tiling
        dict(tile_h=4, tile_w=5),                 # uneven boundary tiles
        dict(tile_h=1, tile_w=1),                 # pixel tiles, all seams
    ]

    def _check_graph(self, grid, features):
        h, w, c = grid.height, grid.width, grid.channels
        expected = _expected_edge_scores(features, h, w, c)
        scored = score_edges(grid)
        self.assertEqual([edge.key for edge in scored], all_edge_keys(h, w))
        for edge in scored:
            self.assertEqual(edge.endpoints, edge_endpoints(h, w, edge.key))
            self.assertTrue(close(edge.score, expected[edge.key]))

    def test_graphs_match_across_tilings(self):
        h, w, c = 7, 10, 5
        features = make_features(h, w, c, seed=202)
        for kwargs in self.LAYOUTS:
            with self.subTest(kwargs=kwargs):
                self._check_graph(make_grid(features, **kwargs), features)

    def test_graphs_match_under_permuted_and_sliced_views(self):
        h, w, c = 6, 9, 3
        features = make_features(h, w, c, seed=203)
        grids = [
            make_grid(features, tile_h=2, tile_w=3, perm=(2, 0, 1)),
            make_grid(features, tile_h=3, tile_w=4, perm=(0, 2, 1)),
            make_grid(features, tile_h=3, tile_w=3, perm=(2, 1, 0)),
            slice_view_grid(features, tile_h=2, tile_w=4),
        ]
        for grid in grids:
            self._check_graph(grid, features)

    def test_graphs_match_under_shuffled_block_order(self):
        h, w, c = 5, 7, 4
        features = make_features(h, w, c, seed=204)
        ordered = make_grid(features, tile_h=2, tile_w=3)
        shuffled = make_grid(features, tile_h=2, tile_w=3, shuffled=True, seed=7)
        a = score_edges(ordered)
        b = score_edges(shuffled)
        self.assertEqual([e.key for e in a], [e.key for e in b])
        for ea, eb in zip(a, b):
            self.assertTrue(close(ea.score, eb.score))
            self.assertEqual(ea.crosses_seam, eb.crosses_seam)


class Layer2ConnectivityTests(unittest.TestCase):
    """L2: whole-image maximin connectivity and batch MSE."""

    def setUp(self):
        self.h, self.w, self.c = 6, 8, 4
        rng = random.Random(303)
        self.features_a = make_features(self.h, self.w, self.c, seed=301)
        self.features_b = make_features(self.h, self.w, self.c, seed=302)
        self.pairs_a = make_pairs(self.h, self.w, 18, seed=311)
        self.pairs_b = make_pairs(self.h, self.w, 12, seed=312,
                                  include_identical=True)

    def _run(self, grid_builder):
        grids = [
            grid_builder(self.features_a),
            grid_builder(self.features_b),
        ]
        output = mal_connectivity_loss(grids, [self.pairs_a, self.pairs_b],
                                       accumulate_grad=False)
        ref_loss, ref_pairs, _ = reference_loss(
            [full_image_features(grids[0]), full_image_features(grids[1])],
            [self.pairs_a, self.pairs_b],
        )
        return output, ref_loss, ref_pairs

    def test_loss_and_scores_match_reference(self):
        def builder(features):
            return make_grid(features, tile_h=2, tile_w=3)

        output, ref_loss, ref_pairs = self._run(builder)
        self.assertEqual(output.total_pairs, 32)  # includes identical pairs
        self.assertTrue(close(output.loss, ref_loss))
        self.assertEqual(len(output.pairs), len(ref_pairs))
        for record, (ref_conn, ref_key) in zip(output.pairs, ref_pairs):
            self.assertTrue(close(record.connectivity, ref_conn))
            self.assertEqual(record.bottleneck_key, ref_key)
            self.assertIn(record.label, (0.0, 1.0))

    def test_invariant_across_tilings_orders_and_views(self):
        builders = [
            lambda f: make_grid(f, tile_h=6, tile_w=8),
            lambda f: make_grid(f, tile_h=2, tile_w=3),
            lambda f: make_grid(f, tile_h=4, tile_w=5),
            lambda f: make_grid(f, tile_h=1, tile_w=1),
            lambda f: make_grid(f, tile_h=2, tile_w=3, shuffled=True, seed=9),
            lambda f: make_grid(f, tile_h=3, tile_w=3, perm=(2, 0, 1)),
            lambda f: make_grid(f, tile_h=2, tile_w=4, perm=(0, 2, 1)),
            lambda f: slice_view_grid(f, tile_h=3, tile_w=2),
        ]
        ref_loss, ref_pairs, _ = reference_loss(
            [self.features_a, self.features_b],
            [self.pairs_a, self.pairs_b],
        )
        for builder in builders:
            output, _, _ = self._run(builder)
            with self.subTest(builder=builder.__name__):
                self.assertTrue(close(output.loss, ref_loss))
                for record, (ref_conn, ref_key) in zip(output.pairs, ref_pairs):
                    self.assertTrue(close(record.connectivity, ref_conn))
                    self.assertEqual(record.bottleneck_key, ref_key)

    def test_maximin_path_equals_exhaustive_bottleneck(self):
        # Independent O(n^3) Floyd-Warshall style check on a small image:
        # maximin connectivity computed directly over all paths.
        h, w, c = 4, 5, 3
        features = make_features(h, w, c, seed=304)
        grid = make_grid(features, tile_h=2, tile_w=2)
        n = h * w
        best = [[-math.inf] * n for _ in range(n)]
        for i in range(n):
            best[i][i] = math.inf
        for edge in score_edges(grid):
            (r0, c0), (r1, c1) = edge.endpoints
            u = pixel_id(h, w, r0, c0)
            v = pixel_id(h, w, r1, c1)
            best[u][v] = best[v][u] = edge.score
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    candidate = min(best[i][k], best[k][j])
                    if candidate > best[i][j]:
                        best[i][j] = candidate
        pairs = make_pairs(h, w, 15, seed=305)
        output = mal_connectivity_loss([grid], [pairs], accumulate_grad=False)
        for record, (a, b, _label) in zip(output.pairs, pairs):
            u = pixel_id(h, w, *a)
            v = pixel_id(h, w, *b)
            if u == v:
                self.assertTrue(close(record.connectivity, 1.0))
            else:
                self.assertTrue(close(record.connectivity, best[u][v]))

    def test_equal_score_tie_uses_smaller_coordinate_key(self):
        # All edges share one score: connectivity must stay deterministic
        # across tilings and the numeric value used in the loss is still the
        # raw edge score (tie-breaking only picks the carrying edge).
        h, w, c = 3, 3, 1
        features = [[[1.0] for _ in range(w)] for _ in range(h)]
        grid_a = make_grid(features, tile_h=1, tile_w=2)
        grid_b = make_grid(features, tile_h=3, tile_w=3, shuffled=True, seed=4)
        pairs = [((0, 0), (2, 2), 1), ((0, 2), (2, 0), 0)]
        out_a = mal_connectivity_loss([grid_a], [pairs], accumulate_grad=False)
        out_b = mal_connectivity_loss([grid_b], [pairs], accumulate_grad=False)
        keys_a = [r.bottleneck_key for r in out_a.pairs]
        keys_b = [r.bottleneck_key for r in out_b.pairs]
        self.assertEqual(keys_a, keys_b)
        for record in out_a.pairs:
            self.assertTrue(close(record.connectivity, 1.0))
            self.assertIsNotNone(record.bottleneck_key)

        # Constructed tie on a cycle (2x2 grid, query A=(0,0), D=(1,1)):
        #
        #   A --eH00(0.5)-- B
        #   |               |
        #  eV00(0.5)       eV01(0.7)
        #   |               |
        #   C --eH10(0.8)-- D
        #
        # Both A-D paths have bottleneck 0.5, so the maximin value is 0.5
        # whichever path is used.  Of the two competing 0.5 edges,
        # eH00 key (0,0,0) < eV00 key (0,0,1); the smaller key must carry
        # the supervision (and hence the gradient), while the reported
        # numeric connectivity stays the raw 0.5.
        feats = [
            [[0.5], [1.0]],
            [[1.0], [0.7]],
        ]
        # Horizontal products: row0 0.5, row1 0.7 -> not the desired profile;
        # solve channel values explicitly for the four target products.
        # Use two independent 1-D equations per row/column via single channel
        # is over-constrained, so derive the unique single-channel solution:
        #   f00*f01 = 0.5, f00*f10 = 0.5, f01*f11 = 0.7, f10*f11 = 0.8
        # Pick f00 = 1 -> f01 = 0.5, f10 = 0.5, then f11 = 0.7/0.5 = 1.4
        # gives f10*f11 = 0.7, conflicting with 0.8.  A cycle's four edge
        # weights cannot all be prescribed with rank-1 vertex features, so
        # accept the achievable profile with the tie we need: weights
        # 0.5, 0.5 on the A edges and equal larger weights elsewhere.
        feats = [
            [[1.0], [0.5]],
            [[0.5], [1.6]],
        ]
        # products: top 0.5, left 0.5, right 0.8, bottom 0.8
        grid = make_grid(feats, tile_h=1, tile_w=1)
        scored = {e.key: e.score for e in score_edges(grid)}
        self.assertTrue(close(scored[(0, 0, 0)], 0.5))
        self.assertTrue(close(scored[(0, 0, 1)], 0.5))
        self.assertTrue(close(scored[(0, 1, 1)], 0.8))
        self.assertTrue(close(scored[(1, 0, 0)], 0.8))
        output = mal_connectivity_loss(
            [grid], [[((0, 0), (1, 1), 1)]], accumulate_grad=False
        )
        record = output.pairs[0]
        self.assertEqual(record.bottleneck_key, (0, 0, 0))
        self.assertTrue(close(record.connectivity, 0.5))
        # The tie decision is independent of tiling and submission order.
        grid_other = make_grid(feats, tile_h=2, tile_w=2, shuffled=True, seed=5)
        output_other = mal_connectivity_loss(
            [grid_other], [[((0, 0), (1, 1), 1)]], accumulate_grad=False
        )
        self.assertEqual(
            output_other.pairs[0].bottleneck_key, record.bottleneck_key
        )
        # Gradient lands on the smaller-key edge's endpoints only: after one
        # backward pass, exactly pixels A=(0,0) and B=(0,1) carry gradient.
        mal_connectivity_loss([grid], [[((0, 0), (1, 1), 1)]])
        nonzero_pixels = set()
        for row in range(2):
            for col in range(2):
                block = grid.owner(row, col)
                if block.gradient.storage.read(
                    block.gradient.layout.address(
                        block._physical_selector(row - block.spec.row0,
                                                 col - block.spec.col0, 0)
                    )
                ) != 0.0:
                    nonzero_pixels.add((row, col))
        self.assertEqual(nonzero_pixels, {(0, 0), (0, 1)})


class Layer3GradientTests(unittest.TestCase):
    """L3: gradients return to each feature block's original storage."""

    def _collect_tiled_grads(self, grids):
        collected = [{} for _ in grids]
        for image_index, grid in enumerate(grids):
            for row in range(grid.height):
                for col in range(grid.width):
                    block = grid.owner(row, col)
                    for channel in range(grid.channels):
                        selector = block._physical_selector(
                            row - block.spec.row0,
                            col - block.spec.col0,
                            channel,
                        )
                        address = block.gradient.layout.address(selector)
                        value = block.gradient.storage.read(address)
                        if value != 0.0:
                            collected[image_index][(row, col, channel)] = value
        return collected
    def test_per_pixel_gradients_match_reference_everywhere(self):
        h, w, c = 6, 8, 4
        features_a = make_features(h, w, c, seed=401)
        features_b = make_features(h, w, c, seed=402)
        pairs_a = make_pairs(h, w, 20, seed=411)
        pairs_b = make_pairs(h, w, 15, seed=412, include_identical=True)

        builders = [
            ("single", lambda f: make_grid(f, tile_h=h, tile_w=w)),
            ("tiled", lambda f: make_grid(f, tile_h=2, tile_w=3)),
            ("pixel", lambda f: make_grid(f, tile_h=1, tile_w=1)),
            ("shuffled",
             lambda f: make_grid(f, tile_h=2, tile_w=3, shuffled=True, seed=3)),
            ("permuted", lambda f: make_grid(f, tile_h=3, tile_w=2,
                                             perm=(2, 1, 0))),
            ("sliced", lambda f: slice_view_grid(f, tile_h=2, tile_w=4)),
        ]
        _, _, ref_grad = reference_loss(
            [features_a, features_b], [pairs_a, pairs_b]
        )
        for name, builder in builders:
            grids = [builder(features_a), builder(features_b)]
            mal_connectivity_loss(grids, [pairs_a, pairs_b])
            tiled_grad = self._collect_tiled_grads(grids)
            with self.subTest(layout=name):
                for image_index in range(2):
                    self.assertEqual(
                        set(tiled_grad[image_index]), set(ref_grad[image_index])
                    )
                    for cell, expected in ref_grad[image_index].items():
                        self.assertTrue(
                            close(tiled_grad[image_index][cell], expected),
                            f"{name}: gradient mismatch at {cell}",
                        )

    def test_repeated_pixel_contributions_all_count(self):
        # Several supervised pairs sharing one bottleneck edge must add up.
        h, w, c = 3, 4, 2
        features = make_features(h, w, c, seed=403)
        grid = make_grid(features, tile_h=1, tile_w=2)
        pairs = [
            ((0, 0), (2, 3), 1),
            ((0, 0), (1, 3), 0),
            ((0, 0), (2, 2), 1),
        ]
        mal_connectivity_loss([grid], [pairs])
        _, _, ref_grad = reference_loss([features], [pairs])
        tiled = self._collect_tiled_grads([grid])[0]
        self.assertEqual(set(tiled), set(ref_grad[0]))
        for cell, expected in ref_grad[0].items():
            self.assertTrue(close(tiled[cell], expected))

    def test_gradient_accumulation_and_zeroing(self):
        h, w, c = 3, 3, 2
        features = make_features(h, w, c, seed=404)
        grid = make_grid(features, tile_h=2, tile_w=2)
        pairs = make_pairs(h, w, 6, seed=414)
        mal_connectivity_loss([grid], [pairs])
        first = self._collect_tiled_grads([grid])[0]
        # A second backward pass accumulates on top (no implicit reset).
        mal_connectivity_loss([grid], [pairs])
        second = self._collect_tiled_grads([grid])[0]
        for cell, value in first.items():
            self.assertTrue(close(second[cell], 2.0 * value))
        grid.zero_grad()
        for block in grid.blocks:
            self.assertTrue(all(v == 0.0 for v in block.gradient.values()))


class InvariantAndPolicyTests(unittest.TestCase):
    def test_degenerate_geometries(self):
        # Single-pixel image: no edges, the only pair is the pixel with
        # itself, connectivity 1.0 and zero gradient.
        features = make_features(1, 1, 3, seed=601)
        grid = make_grid(features, tile_h=1, tile_w=1)
        output = mal_connectivity_loss([grid], [[((0, 0), (0, 0), 1)]])
        self.assertTrue(close(output.loss, 0.0))
        self.assertEqual(output.pairs[0].bottleneck_index, -1)
        for block in grid.blocks:
            self.assertTrue(all(v == 0.0 for v in block.gradient.values()))

        # One-row and one-column strips: only one edge orientation exists.
        for dims, tile in [((1, 5, 2), (1, 2)), ((5, 1, 2), (2, 1))]:
            with self.subTest(dims=dims):
                h, w, c = dims
                features = make_features(h, w, c, seed=602)
                grid = make_grid(features, tile_h=tile[0], tile_w=tile[1])
                pairs = make_pairs(h, w, 6, seed=603, include_identical=True)
                output = mal_connectivity_loss([grid], [pairs],
                                               accumulate_grad=False)
                _, ref_pairs, _ = reference_loss([features], [pairs])
                for record, (ref_conn, ref_key) in zip(output.pairs, ref_pairs):
                    self.assertTrue(close(record.connectivity, ref_conn))
                    self.assertEqual(record.bottleneck_key, ref_key)

    def test_full_image_reconstruction_is_forbidden(self):
        features = make_features(3, 3, 2, seed=501)
        grid = make_grid(features, tile_h=2, tile_w=2)
        with self.assertRaises(FullImageReconstructionError):
            grid.reassemble()

    def test_supervision_traceable_by_original_coordinates(self):
        h, w, c = 4, 4, 3
        features = make_features(h, w, c, seed=502)
        grid = make_grid(features, tile_h=2, tile_w=2)
        pairs = [((0, 0), (3, 3), 1), ((1, 0), (2, 3), 0)]
        output = mal_connectivity_loss([grid], [pairs], accumulate_grad=False)
        audit = output.audit_edges()
        self.assertEqual(len(audit), 2)
        scored_index = {
            edge.key: edge for edge in score_edges(grid)
        }
        for entry, (a, b, _label) in zip(audit, pairs):
            # The pair endpoints are canonicalised by original coordinate,
            # the earlier endpoint first.
            self.assertEqual(entry["endpoints"][0], min(a, b))
            self.assertEqual(entry["endpoints"][1], max(a, b))
            # The supervised bottleneck edge resolves through its coordinate
            # key to a real four-neighbour edge of the image, and the reported
            # connectivity is that exact edge's raw score (so every label is
            # traceable end to end in original-image coordinates).
            key = entry["edge_key"]
            self.assertIn(key, scored_index)
            edge_endpoints(h, w, key)  # raises if the key is out of image
            self.assertTrue(
                close(entry["connectivity"], scored_index[key].score)
            )
            self.assertIsInstance(key, tuple)

    def test_invalid_labels_and_geometry_are_rejected(self):
        features = make_features(3, 3, 2, seed=503)
        grid = make_grid(features, tile_h=2, tile_w=2)
        with self.assertRaises(ValueError):
            mal_connectivity_loss([grid], [[((0, 0), (1, 1), 2)]])
        with self.assertRaises(IndexError):
            mal_connectivity_loss([grid], [[((0, 0), (9, 9), 1)]])

    def test_short_training_run_reduces_loss(self):
        h, w, c = 4, 4, 3
        features = make_features(h, w, c, seed=504)
        pairs = make_pairs(h, w, 12, seed=514)
        grid = make_grid(features, tile_h=2, tile_w=2)
        lr = 0.05
        losses = []
        for _ in range(12):
            grid.zero_grad()
            output = mal_connectivity_loss([grid], [pairs])
            losses.append(output.loss)
            # Plain gradient descent written back through the block storages.
            for block in grid.blocks:
                for address in block.feature.layout.addresses():
                    grad = block.gradient.storage.read(address)
                    block.feature.storage.write(
                        address,
                        block.feature.storage.read(address) - lr * grad,
                    )
        self.assertLess(losses[-1], losses[0])
        # Gradient descent on a non-convex connectivity objective need not be
        # monotone step to step; what matters is a net decrease and finite
        # values throughout the run.
        self.assertTrue(all(math.isfinite(value) for value in losses))
        self.assertLess(losses[-1], losses[0] * 0.75)


if __name__ == "__main__":
    unittest.main(verbosity=2)
