"""Tests for the whole-image bottleneck connectivity loss.

Run with:  python3 -B -m unittest discover -s tests -v
(or)       python3 -B tests/test_connectivity.py
"""

import math
import os
import random
import sys
import unittest
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stridequay import (  # noqa: E402
    ConnectivityLoss,
    connectivity_loss,
    connectivity_scores,
    tensor,
    select,
    permute,
    reshape,
    materialize,
)
from stridequay.connectivity import Grid, bottleneck_connections, build_edges  # noqa: E402


# ---------------------------------------------------------------------------
# Independent oracle: Floyd-Warshall widest path over the total edge order.
# ---------------------------------------------------------------------------

def edge_order_key(e):
    return (-e.score, e.key)


def stronger(e1, e2):
    if e2 is None:
        return e1
    if e1 is None:
        return None
    return e1 if edge_order_key(e1) < edge_order_key(e2) else e2


def weaker(e1, e2):
    # The bottleneck of a concatenated path is its WEAKEST edge, i.e. the
    # edge with the larger total-order key.
    if e1 is None:
        return e2
    if e2 is None:
        return e1
    return e1 if edge_order_key(e1) > edge_order_key(e2) else e2


def brute_force_bottleneck(grid, a, b):
    """Enumerate all simple a-b paths; return the optimal bottleneck Edge."""
    from collections import defaultdict
    adj = defaultdict(list)
    for e in build_edges(grid):
        adj[e.u].append((e.v, e))
        adj[e.v].append((e.u, e))
    best = None

    def dfs(node, visited, path_edges):
        nonlocal best
        if node == b:
            if path_edges:
                bottleneck = max(path_edges, key=edge_order_key)
                if best is None or edge_order_key(bottleneck) < edge_order_key(best):
                    best = bottleneck
            return
        for nxt, edge in adj[node]:
            if nxt not in visited:
                visited.add(nxt)
                path_edges.append(edge)
                dfs(nxt, visited, path_edges)
                path_edges.pop()
                visited.remove(nxt)

    dfs(a, {a}, [])
    return best


def floyd_bottlenecks(grid):
    n = grid.H * grid.W
    best = [[None] * n for _ in range(n)]
    for e in build_edges(grid):
        best[e.u][e.v] = e
        best[e.v][e.u] = e
    for k in range(n):
        for i in range(n):
            if best[i][k] is None:
                continue
            for j in range(n):
                if i == j or best[k][j] is None:
                    continue
                candidate = weaker(best[i][k], best[k][j])
                if best[i][j] is None or edge_order_key(candidate) < edge_order_key(best[i][j]):
                    best[i][j] = candidate
    return best


def make_grid(H, W, D, values):
    """values: flat row-major list of length H*W*D."""
    def reader(r, c, k):
        return values[(r * W + c) * D + k]
    return Grid(H, W, D, reader)


def random_features(rng, H, W, D, scale=1.0):
    return [rng.uniform(-scale, scale) for _ in range(H * W * D)]


class OracleTests(unittest.TestCase):
    def test_krt_matches_floyd_on_random_grids(self):
        rng = random.Random(20261209)
        for case in range(40):
            H = rng.randint(1, 4)
            W = rng.randint(1, 5)
            D = rng.randint(1, 4)
            values = random_features(rng, H, W, D)
            grid = make_grid(H, W, D, values)
            best = floyd_bottlenecks(grid)
            pairs = list(combinations(range(H * W), 2))
            conns = bottleneck_connections(grid, pairs)
            self.assertEqual(len(conns), len(pairs))
            for (i, j), conn in zip(pairs, conns):
                oracle_edge = best[i][j]
                self.assertIsNotNone(oracle_edge, f'case {case} pair {(i, j)} unreachable')
                self.assertAlmostEqual(conn.score, oracle_edge.score, places=12,
                                       msg=f'case {case} {(H,W,D)} pair {(i,j)} score')
                self.assertEqual(conn.edge.key, oracle_edge.key,
                                 msg=f'case {case} pair {(i,j)} selected edge differs: '
                                     f'{conn.edge.key} vs {oracle_edge.key}')

    def test_all_equal_scores_use_coordinate_tiebreak(self):
        for H, W in ((2, 2), (2, 3), (3, 3), (1, 5)):
            D = 1
            grid = make_grid(H, W, D, [1.0] * (H * W))
            best = floyd_bottlenecks(grid)
            pairs = list(combinations(range(H * W), 2))
            conns = bottleneck_connections(grid, pairs)
            for (i, j), conn in zip(pairs, conns):
                oracle = best[i][j]
                self.assertEqual(conn.edge.key, oracle.key,
                                 msg=f'tie grid {(H,W)} pair {(i,j)}')
                self.assertEqual(conn.score, 1.0)

    def test_forced_score_ties(self):
        # D=2 features chosen so several edges share exact inner products.
        H, W, D = 3, 3, 2
        # Each pixel gets one of a small set of vectors; dot products collide.
        vectors = [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
        rng = random.Random(7)
        values = []
        for _ in range(H * W):
            v = vectors[rng.randrange(len(vectors))]
            values.extend(v)
        grid = make_grid(H, W, D, values)
        best = floyd_bottlenecks(grid)
        pairs = list(combinations(range(H * W), 2))
        conns = bottleneck_connections(grid, pairs)
        tied = 0
        for (i, j), conn in zip(pairs, conns):
            oracle = best[i][j]
            self.assertEqual(conn.edge.key, oracle.key)
            self.assertAlmostEqual(conn.score, oracle.score, places=12)
            tied += 1
        self.assertGreater(tied, 0)

    def test_krt_matches_brute_force_paths(self):
        rng = random.Random(4242)
        for case in range(12):
            H = rng.randint(2, 3)
            W = rng.randint(2, 4)
            D = rng.randint(1, 3)
            values = random_features(rng, H, W, D, scale=2.0)
            grid = make_grid(H, W, D, values)
            pairs = list(combinations(range(H * W), 2))
            conns = bottleneck_connections(grid, pairs)
            for (i, j), conn in zip(pairs, conns):
                oracle = brute_force_bottleneck(grid, i, j)
                self.assertIsNotNone(oracle)
                self.assertAlmostEqual(conn.score, oracle.score, places=12,
                                       msg=f'brute mismatch case {case} pair {(i,j)}')
                self.assertEqual(conn.edge.key, oracle.key,
                                 msg=f'brute edge mismatch case {case} pair {(i,j)}')


class HandComputedTests(unittest.TestCase):
    def test_2x2_single_pair_routing(self):
        # D=1 features:
        #   (0,0)=1  (0,1)=2
        #   (1,0)=3  (1,1)=4
        grid = make_grid(2, 2, 1, [1, 2, 3, 4])
        # Diagonal ((0,0),(1,1)): best bottleneck is 3 via left vertical
        # edge ((0,0)-(1,0), score 3) then bottom edge score 12.
        result = connectivity_loss(
            [[[1.0], [2.0]], [[3.0], [4.0]]],
            pairs=[((0, 0), (1, 1))], labels=[1.0])
        self.assertAlmostEqual(result.loss, 4.0, places=12)
        self.assertAlmostEqual(result.scores[0], 3.0, places=12)
        edge = result.selected_edges[0]
        self.assertEqual(edge.key, ((0, 0), (1, 0)))
        g = result.grad
        self.assertAlmostEqual(g.at(0, 0, 0), 12.0, places=10)  # d=4 * f_v=3
        self.assertAlmostEqual(g.at(1, 0, 0), 4.0, places=10)   # d=4 * f_u=1
        self.assertAlmostEqual(g.at(0, 1, 0), 0.0, places=12)
        self.assertAlmostEqual(g.at(1, 1, 0), 0.0, places=12)

    def test_2x2_two_pairs_full_batch_scale(self):
        features = [[[1.0], [2.0]], [[3.0], [4.0]]]
        pairs = [((0, 0), (1, 1)), ((0, 1), (1, 0))]
        labels = [1.0, 0.0]
        result = connectivity_loss(features, pairs=pairs, labels=labels)
        # Pair0: s=3 y=1 err=2 -> sse 4; pair1: s=8 y=0 err=8 -> sse 64.
        self.assertAlmostEqual(result.loss, 34.0, places=12)
        self.assertEqual(result.scores, (3.0, 8.0))
        # T=2 -> upstream per term = error.
        g = result.grad
        self.assertAlmostEqual(g.at(0, 0, 0), 6.0, places=10)   # 2*3
        self.assertAlmostEqual(g.at(1, 0, 0), 2.0, places=10)   # 2*1
        self.assertAlmostEqual(g.at(0, 1, 0), 32.0, places=10)   # 8*4
        self.assertAlmostEqual(g.at(1, 1, 0), 16.0, places=10)   # 8*2

    def test_result_object_access_modes(self):
        result = connectivity_loss(
            [[[1.0], [2.0]], [[3.0], [4.0]]],
            pairs=[((0, 0), (1, 1))], labels=[1.0])
        self.assertAlmostEqual(float(result), 4.0)
        self.assertAlmostEqual(result['loss'], 4.0)
        self.assertEqual(result['scores'], (3.0,))
        loss, grad = result
        self.assertIs(grad, result.grad)
        self.assertTrue(hasattr(grad, 'at'))
        # Nested indexing also works.
        self.assertAlmostEqual(grad[0][0][0], 12.0)
        self.assertIsInstance(result.grad_tensor, type(tensor((1,), [0])))
        self.assertEqual(result.grad_tensor.shape, (2, 2, 1))


class FiniteDifferenceGradientTests(unittest.TestCase):
    def _fd_check(self, features, pairs, labels, *, eps=1e-5, tol=2e-4):
        base = [row[:] for row in features] if isinstance(features, list) else None

        def loss_of(feat):
            return connectivity_loss(feat, pairs=pairs, labels=labels).loss

        loss0 = loss_of(features)
        H, W, D = len(features), len(features[0]), len(features[0][0])
        result = connectivity_loss(features, pairs=pairs, labels=labels)
        max_err = 0.0
        for r in range(H):
            for c in range(W):
                for k in range(D):
                    plus = [plane[:] for plane in features]
                    plus[r] = [row[:] for row in plus[r]]
                    plus[r][c] = list(plus[r][c])
                    plus[r][c][k] = features[r][c][k] + eps
                    minus = [plane[:] for plane in features]
                    minus[r] = [row[:] for row in minus[r]]
                    minus[r][c] = list(minus[r][c])
                    minus[r][c][k] = features[r][c][k] - eps
                    fd = (loss_of(plus) - loss_of(minus)) / (2 * eps)
                    got = result.grad.at(r, c, k)
                    max_err = max(max_err, abs(fd - got))
                    self.assertLess(abs(fd - got), tol,
                                    msg=f'grad mismatch at ({r},{c},{k}): analytic={got} fd={fd}')
        self.assertLess(max_err, tol)
        return result, max_err

    def test_random_nested_features(self):
        rng = random.Random(123)
        H, W, D = 3, 4, 3
        features = [[[rng.uniform(-1, 1) for _ in range(D)] for _ in range(W)]
                    for _ in range(H)]
        pairs = [((0, 0), (2, 3)), ((0, 1), (1, 2)), ((1, 0), (2, 1)),
                 ((0, 3), (2, 0)), ((1, 1), (1, 3)), ((0, 0), (0, 2))]
        labels = [1, 0, 1, 0, 1, 0]
        self._fd_check(features, pairs, labels)

    def test_single_channel(self):
        rng = random.Random(5)
        H, W = 4, 3
        features = [[[rng.uniform(-2, 2)] for _ in range(W)] for _ in range(H)]
        pairs = list(combinations([(r, c) for r in range(H) for c in range(W)], 2))[:12]
        labels = [rng.randrange(2) for _ in pairs]
        self._fd_check(features, pairs, labels, eps=1e-6, tol=5e-5)

    def test_stridequay_tensor_storage_gradient(self):
        rng = random.Random(99)
        H, W, D = 3, 3, 2
        flat = [rng.uniform(-1, 1) for _ in range(H * W * D)]
        feat = tensor((H, W, D), flat)
        pairs = [((0, 0), (2, 2)), ((0, 2), (2, 0)), ((1, 0), (1, 2)), ((0, 1), (2, 1))]
        labels = [1, 0, 1, 0]
        result = connectivity_loss(feat, pairs=pairs, labels=labels)
        eps = 1e-6
        max_err = 0.0
        for r in range(H):
            for c in range(W):
                for k in range(D):
                    addr = feat.layout.address((r, c, k))
                    old = feat.storage.read(addr)
                    feat.storage.write(addr, old + eps)
                    lp = connectivity_loss(feat, pairs=pairs, labels=labels).loss
                    feat.storage.write(addr, old - eps)
                    lm = connectivity_loss(feat, pairs=pairs, labels=labels).loss
                    feat.storage.write(addr, old)
                    fd = (lp - lm) / (2 * eps)
                    got = result.grad_tensor.at(r, c, k)
                    max_err = max(max_err, abs(fd - got))
                    self.assertLess(abs(fd - got), 1e-4,
                                    msg=f'tensor grad ({r},{c},{k}) {got} vs fd {fd}')
        self.assertLess(max_err, 1e-4)
        # Feature storage must not be modified by the loss itself.
        self.assertAlmostEqual(feat.at(1, 1, 0), flat[(1 * W + 1) * D])


class TileAndLayoutInvarianceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = random.Random(2024)
        cls.H, cls.W, cls.D = 4, 6, 3
        cls.flat = [rng.uniform(-1.0, 1.0) for _ in range(cls.H * cls.W * cls.D)]
        cls.F = tensor((cls.H, cls.W, cls.D), cls.flat)
        cls.pairs = [((0, 0), (3, 5)), ((0, 5), (3, 0)), ((1, 2), (2, 3)),
                     ((0, 1), (3, 4)), ((2, 0), (1, 5)), ((0, 3), (3, 2)),
                     ((1, 1), (3, 3)), ((0, 0), (1, 1))]
        cls.labels = [1, 0, 1, 0, 0, 1, 1, 0]
        cls.full = connectivity_loss(cls.F, pairs=cls.pairs, labels=cls.labels)

    def assertSameAsFull(self, result, msg=''):
        self.assertAlmostEqual(result.loss, self.full.loss, places=12, msg=msg)
        self.assertEqual(len(result.scores), len(self.full.scores), msg=msg)
        for a, b in zip(result.scores, self.full.scores):
            self.assertAlmostEqual(a, b, places=12, msg=f'{msg} score {a} vs {b}')
        for ea, eb in zip(result.selected_edges, self.full.selected_edges):
            self.assertEqual(ea.key, eb.key, msg=f'{msg} edge key {ea.key} vs {eb.key}')
        for r in range(self.H):
            for c in range(self.W):
                for k in range(self.D):
                    self.assertAlmostEqual(result.grad.at(r, c, k),
                                           self.full.grad.at(r, c, k), places=10,
                                           msg=f'{msg} grad ({r},{c},{k})')

    def test_whole_nested_matches_tensor(self):
        nested = [[[self.F.at(r, c, k) for k in range(self.D)] for c in range(self.W)]
                  for r in range(self.H)]
        result = connectivity_loss(nested, pairs=self.pairs, labels=self.labels)
        self.assertSameAsFull(result, 'nested')

    def test_tile_views_2x2(self):
        th, tw = 2, 2
        tiles, origins = [], []
        for r0 in range(0, self.H, th):
            for c0 in range(0, self.W, tw):
                tiles.append(select(self.F, slice(r0, r0 + th), slice(c0, c0 + tw), slice(None)))
                origins.append((r0, c0))
        result = connectivity_loss(tiles, origins=origins, pairs=self.pairs, labels=self.labels)
        self.assertSameAsFull(result, 'tiles 2x2 views')
        self.assertIsNotNone(result.tile_gradients)
        # Per-tile gradients equal the corresponding canonical slice.
        for tg, (r0, c0) in zip(result.tile_gradients, origins):
            for lr in range(th):
                for lc in range(tw):
                    for k in range(self.D):
                        self.assertAlmostEqual(tg['gradient'].at(lr, lc, k),
                                               self.full.grad.at(r0 + lr, c0 + lc, k),
                                               places=10)

    def test_tile_materialized_copies_different_partitions(self):
        for th, tw in ((1, 3), (4, 2), (2, 3), (1, 6)):
            tiles, origins = [], []
            for r0 in range(0, self.H, th):
                for c0 in range(0, self.W, tw):
                    view = select(self.F, slice(r0, r0 + th), slice(c0, c0 + tw), slice(None))
                    tiles.append(materialize(view))
                    origins.append((r0, c0))
            result = connectivity_loss(tiles, origins=origins, pairs=self.pairs,
                                       labels=self.labels)
            self.assertSameAsFull(result, f'tiles {th}x{tw} copies')

    def test_stacked_tile_tensor(self):
        th, tw = 2, 3
        origins = [(r0, c0) for r0 in range(0, self.H, th) for c0 in range(0, self.W, tw)]
        data = []
        for r0, c0 in origins:
            for lr in range(th):
                for lc in range(tw):
                    data.extend(self.F.at(r0 + lr, c0 + lc, k) for k in range(self.D))
        stacked = tensor((len(origins), th, tw, self.D), data)
        result = connectivity_loss(stacked, origins=origins, pairs=self.pairs,
                                   labels=self.labels)
        self.assertSameAsFull(result, 'stacked tiles')

    def test_blocked_tensor_grid_block_layout(self):
        th, tw = 2, 2
        GH, GW = self.H // th, self.W // tw
        data = []
        for gh in range(GH):
            for gw in range(GW):
                for lr in range(th):
                    for lc in range(tw):
                        for k in range(self.D):
                            data.append(self.F.at(gh * th + lr, gw * tw + lc, k))
        blocked = tensor((GH, GW, th, tw, self.D), data)
        result = connectivity_loss(blocked, tile_size=(th, tw), pairs=self.pairs,
                                   labels=self.labels)
        self.assertSameAsFull(result, 'blocked grid_block')

    def test_channels_first_permuted_view(self):
        chw = permute(self.F, (2, 0, 1))  # (D, H, W), non-contiguous view
        result = connectivity_loss(chw, channels_first=True, pairs=self.pairs,
                                   labels=self.labels)
        self.assertSameAsFull(result, 'channels-first permute')

    def test_flattened_reshape_view(self):
        flat = reshape(self.F, (self.H * self.W, self.D))
        result = connectivity_loss(flat, image_shape=(self.H, self.W),
                                   pairs=self.pairs, labels=self.labels)
        self.assertSameAsFull(result, 'flattened reshape')

    def test_label_map_and_matrix_derivation(self):
        # Region map: two regions with a diagonal split.
        region = [[0 if r < 2 else 1 for c in range(self.W)] for r in range(self.H)]
        map_result = connectivity_loss(self.F, region)
        all_pairs = list(combinations(
            [(r, c) for r in range(self.H) for c in range(self.W)], 2))
        labels = [1 if region[a[0]][a[1]] == region[b[0]][b[1]] else 0
                  for a, b in all_pairs]
        explicit = connectivity_loss(self.F, pairs=all_pairs, labels=labels)
        self.assertAlmostEqual(map_result.loss, explicit.loss, places=12)
        for a, b in zip(map_result.scores, explicit.scores):
            self.assertAlmostEqual(a, b, places=12)
        # Pair matrix form (N x N).
        N = self.H * self.W
        matrix = [[0.0] * N for _ in range(N)]
        for idx_a, (ra, ca) in enumerate((r, c) for r in range(self.H) for c in range(self.W)):
            for idx_b, (rb, cb) in enumerate((r, c) for r in range(self.H) for c in range(self.W)):
                matrix[idx_a][idx_b] = 1.0 if region[ra][ca] == region[rb][cb] else 0.0
        matrix_result = connectivity_loss(self.F, matrix)
        self.assertAlmostEqual(matrix_result.loss, explicit.loss, places=12)


class ApiConventionTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(31)
        self.F = [[[rng.uniform(-1, 1) for _ in range(2)] for _ in range(3)] for _ in range(3)]
        self.pairs = [((0, 0), (2, 2)), ((0, 2), (2, 0)), ((1, 0), (1, 2))]
        self.labels = [1, 0, 1]
        self.expected = connectivity_loss(self.F, pairs=self.pairs, labels=self.labels)

    def test_positional_pairs_labels_order(self):
        r1 = connectivity_loss(self.F, self.pairs, self.labels)  # (features, pairs, labels)
        r2 = connectivity_loss(self.F, self.labels, self.pairs)  # (features, labels, pairs)
        self.assertAlmostEqual(r1.loss, self.expected.loss, places=12)
        self.assertAlmostEqual(r2.loss, self.expected.loss, places=12)

    def test_keyword_aliases(self):
        flat_pairs = [(r1 * 3 + c1, r2 * 3 + c2)
                      for (r1, c1), (r2, c2) in self.pairs]
        r = connectivity_loss(self.F, pair_indices=flat_pairs, pair_labels=self.labels)
        self.assertAlmostEqual(r.loss, self.expected.loss, places=12)
        r2 = connectivity_loss(self.F, pair_coordinates=self.pairs, targets=self.labels)
        self.assertAlmostEqual(r2.loss, self.expected.loss, places=12)

    def test_criterion_class(self):
        criterion = ConnectivityLoss()
        r = criterion(self.F, self.pairs, self.labels)
        self.assertAlmostEqual(r.loss, self.expected.loss, places=12)

    def test_scores_only(self):
        r = connectivity_scores(self.F, self.pairs)
        self.assertIsNone(r.loss)
        self.assertEqual(r.scores, self.expected.scores)
        self.assertEqual(len(r.selected_edges), len(self.pairs))

    def test_batch_4d_pooled(self):
        # Two identical images; batch loss is the pooled MSE over all six
        # terms, so the loss equals the single-image MSE while each image's
        # gradient is scaled by 1/B relative to a standalone single-image
        # mean (the pooled denominator counts every term).
        batch = [self.F, [row[:] for row in self.F]]
        pairs_b = [self.pairs, self.pairs]
        labels_b = [self.labels, self.labels]
        r = connectivity_loss(batch, pairs=pairs_b, labels=labels_b)
        self.assertAlmostEqual(r.loss, self.expected.loss, places=12)
        self.assertEqual(r.grad_tensor.shape, (2, 3, 3, 2))
        for b in range(2):
            for rr in range(3):
                for cc in range(3):
                    for k in range(2):
                        self.assertAlmostEqual(r.grad_tensor.at(b, rr, cc, k),
                                               self.expected.grad.at(rr, cc, k) / 2.0,
                                               places=10)

    def test_batch_finite_difference(self):
        rng = random.Random(777)
        H, W, D = 2, 3, 2
        img0 = [[[rng.uniform(-1, 1) for _ in range(D)] for _ in range(W)] for _ in range(H)]
        img1 = [[[rng.uniform(-1, 1) for _ in range(D)] for _ in range(W)] for _ in range(H)]
        batch = [img0, img1]
        pairs = [((0, 0), (1, 2)), ((0, 2), (1, 0)), ((0, 1), (1, 1))]
        labels = [1, 0, 1]
        pairs_b = [pairs, pairs]
        labels_b = [labels, [0, 1, 0]]
        result = connectivity_loss(batch, pairs=pairs_b, labels=labels_b)
        eps = 1e-6
        for b, img in enumerate(batch):
            for r in range(H):
                for c in range(W):
                    for k in range(D):
                        bp = [im if bi != b else [row[:] for row in im] for bi, im in enumerate(batch)]
                        bp[b] = [row[:] for row in batch[b]]
                        bp[b][r] = [vec[:] for vec in bp[b][r]]
                        bp[b][r][c] = list(bp[b][r][c])
                        bp[b][r][c][k] += eps
                        bm = [im if bi != b else [row[:] for row in im] for bi, im in enumerate(batch)]
                        bm[b] = [row[:] for row in batch[b]]
                        bm[b][r] = [vec[:] for vec in bm[b][r]]
                        bm[b][r][c] = list(bm[b][r][c])
                        bm[b][r][c][k] -= eps
                        lp = connectivity_loss(bp, pairs=pairs_b, labels=labels_b).loss
                        lm = connectivity_loss(bm, pairs=pairs_b, labels=labels_b).loss
                        fd = (lp - lm) / (2 * eps)
                        got = result.grad_tensor.at(b, r, c, k)
                        self.assertLess(abs(fd - got), 1e-4,
                                        msg=f'batch grad ({b},{r},{c},{k}) {got} vs fd {fd}')

    def test_unknown_label_rejected(self):
        with self.assertRaises(ValueError):
            connectivity_loss(self.F, pairs=self.pairs, labels=[2, 0, 1])

    def test_missing_labels_rejected(self):
        with self.assertRaises(ValueError):
            connectivity_loss(self.F, pairs=self.pairs)


class SeamEdgeTests(unittest.TestCase):
    def test_seam_edges_are_global_adjacency(self):
        # 2x4 grid split into two 2x2 tiles at the column seam c=1|2.
        H, W, D = 2, 4, 1
        # Corridor weights (products): top seam (0,1)-(0,2) has score 5 and
        # is the unique bottleneck of the direct seam pair; detours are weak.
        values = [2.0, 5.0, 1.0, 5.0,
                  2.0, 1.0, 1.0, 1.0]
        F = tensor((H, W, D), values)
        grid = Grid(H, W, D, lambda r, c, k: F.at(r, c, k))
        keys = {e.key for e in build_edges(grid)}
        self.assertIn(((0, 1), (0, 2)), keys)  # top cross-block seam
        self.assertIn(((1, 1), (1, 2)), keys)  # bottom cross-block seam

        seam_pair = [((0, 1), (0, 2))]
        full = connectivity_loss(F, pairs=seam_pair, labels=[1.0])
        self.assertAlmostEqual(full.scores[0], 5.0, places=12)
        self.assertEqual(full.selected_edges[0].key, ((0, 1), (0, 2)))

        tiles = [select(F, slice(None), slice(0, 2), slice(None)),
                 select(F, slice(None), slice(2, 4), slice(None))]
        tiled = connectivity_loss(tiles, origins=[(0, 0), (0, 2)],
                                 pairs=seam_pair, labels=[1.0])
        self.assertAlmostEqual(tiled.loss, full.loss, places=12)
        self.assertAlmostEqual(tiled.scores[0], full.scores[0], places=12)
        self.assertEqual(tiled.selected_edges[0].key, full.selected_edges[0].key)
        # Gradient must land on the two seam endpoints' original features.
        self.assertAlmostEqual(tiled.grad.at(0, 1, 0), full.grad.at(0, 1, 0), places=12)
        self.assertAlmostEqual(tiled.grad.at(0, 2, 0), full.grad.at(0, 2, 0), places=12)

    def test_tiled_matches_whole_on_seam_crossing_pairs(self):
        rng = random.Random(808)
        H, W, D = 3, 5, 2
        flat = [rng.uniform(-1, 1) for _ in range(H * W * D)]
        F = tensor((H, W, D), flat)
        pairs = [((r, c), (r, c + 1))
                 for r in range(H) for c in (1, 2, 3)]  # includes seams at c=2
        labels = [rng.randrange(2) for _ in pairs]
        full = connectivity_loss(F, pairs=pairs, labels=labels)
        tiles, origins = [], []
        for r0 in range(0, H, 2):
            for c0 in range(0, W, 2):
                r1 = min(r0 + 2, H)
                c1 = min(c0 + 2, W)
                tiles.append(select(F, slice(r0, r1), slice(c0, c1), slice(None)))
                origins.append((r0, c0))
        tiled = connectivity_loss(tiles, origins=origins, pairs=pairs, labels=labels)
        self.assertAlmostEqual(tiled.loss, full.loss, places=12)
        for a, b in zip(tiled.scores, full.scores):
            self.assertAlmostEqual(a, b, places=12)
        for ea, eb in zip(tiled.selected_edges, full.selected_edges):
            self.assertEqual(ea.key, eb.key)


if __name__ == '__main__':
    unittest.main(verbosity=2)
