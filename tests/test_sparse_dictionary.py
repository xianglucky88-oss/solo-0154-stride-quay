"""Conformance tests for the held-out sparse-dictionary workflow.

Runs with the standard library::

    python3 -m unittest discover -s tests -v

and is also collected by pytest.  Only the Python standard library and the
stridequay package are used.
"""
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stridequay import (  # noqa: E402
    SparseEnd,
    build_feature_ends,
    dictionary_gradient,
    distributed_sparse,
    heldout_loss,
    sparse_dictionary,
    sparse_codes,
    train_sparse_dictionary,
)


def close(a, b, tol=1e-8):
    return abs(a - b) <= tol + 1e-10 * max(abs(a), abs(b))


def matrix(tensor_value):
    shape = tensor_value.shape
    flat = tensor_value.values()
    return [list(flat[r * shape[1]:(r + 1) * shape[1]]) for r in range(shape[0])]


class SparseCodingTests(unittest.TestCase):
    def test_recovers_planted_codes_with_shrinkage_and_zeros(self):
        d = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
        true = [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
        x = [[d[f][0] * c0 + d[f][1] * c1 for f in range(3)] for c0, c1 in true]
        codes = matrix(sparse_codes(x, d, (0, 1, 2), 0.02, 0.01, tolerance=1e-12))
        self.assertEqual(len(codes), 3)
        # Penalties shrink the planted coefficients but preserve the support
        # pattern's exact zeros through soft thresholding.
        self.assertAlmostEqual(codes[0][0], 0.99005, delta=1e-4)
        self.assertEqual(codes[0][1], 0.0)
        self.assertEqual(codes[1][0], 0.0)
        self.assertAlmostEqual(codes[1][1], 0.99005, delta=1e-4)
        self.assertAlmostEqual(codes[2][0], codes[2][1], delta=1e-6)

    def test_kkt_optimality_on_random_problems(self):
        rng = random.Random(7)
        for _ in range(4):
            n, e, k = 3, rng.randint(2, 5), rng.randint(1, 4)
            l1, l2 = 0.05, 0.02
            x = [[rng.uniform(-2, 2) for _ in range(e)] for _ in range(n)]
            d = [[rng.uniform(-1, 1) for _ in range(k)] for _ in range(e)]
            codes = matrix(sparse_codes(x, d, tuple(range(e)), l1, l2, tolerance=1e-12))
            for r in range(n):
                residual = [sum(d[i][j] * codes[r][j] for j in range(k)) - x[r][i]
                            for i in range(e)]
                for j in range(k):
                    smooth = 2 * sum(d[i][j] * residual[i] for i in range(e)) + 2 * l2 * codes[r][j]
                    if codes[r][j] > 1e-9:
                        self.assertAlmostEqual(smooth + l1, 0.0, delta=1e-6)
                    elif codes[r][j] < -1e-9:
                        self.assertAlmostEqual(smooth - l1, 0.0, delta=1e-6)
                    else:
                        self.assertLessEqual(abs(smooth), l1 + 1e-6)


class LossGradientTests(unittest.TestCase):
    def test_gradient_matches_finite_differences(self):
        rng = random.Random(11)
        n, f, k = 4, 6, 3
        held = (3, 4, 5)
        encoding = (0, 1, 2)
        x = [[rng.uniform(-1, 1) for _ in range(f)] for _ in range(n)]
        d = [[rng.uniform(-1, 1) for _ in range(k)] for _ in range(f)]
        result = sparse_dictionary(x, d, encoding, held, 0.05, 0.02, tolerance=1e-12)
        codes = matrix(result.codes)
        grad = matrix(result.gradient)
        self.assertEqual(result.gradient.shape, (f, k))
        for f_idx in encoding:
            self.assertTrue(all(v == 0.0 for v in grad[f_idx]))
        eps = 1e-6
        for f_idx in held:
            for j in range(k):
                dp = [row[:] for row in d]
                dm = [row[:] for row in d]
                dp[f_idx][j] += eps
                dm[f_idx][j] -= eps
                numeric = (heldout_loss(x, dp, codes, held) - heldout_loss(x, dm, codes, held)) / (2 * eps)
                self.assertAlmostEqual(grad[f_idx][j], numeric, delta=2e-6)

    def test_loss_is_mean_over_all_batch_held_entries(self):
        x = [[1.0, 2.0], [3.0, 4.0]]
        d = [[1.0, 0.0], [0.0, 1.0]]
        # With D = I, reconstruction X_hat = C @ D^T = C, so codes = X gives zero loss.
        codes = [[1.0, 2.0], [3.0, 4.0]]
        self.assertEqual(heldout_loss(x, d, codes, (0, 1)), 0.0)
        # Hold only feature 1 with zero codes: residual values 2 and 4 ->
        # mean squared = (4 + 16) / 2 = 10.
        self.assertAlmostEqual(heldout_loss(x, d, [[0.0, 0.0], [0.0, 0.0]], (1,)), 10.0)
        g = dictionary_gradient(x, d, [[0.0, 0.0], [0.0, 0.0]], (1,), full_shape=False)
        # R = [2, 4], C = 0 -> gradient is zero.
        self.assertTrue(all(v == 0.0 for v in g.values()))


class DistributedEndsTests(unittest.TestCase):
    def test_permuted_ends_match_central_and_route_gradients(self):
        rng = random.Random(23)
        for case in range(5):
            n, f, k = rng.randint(2, 6), rng.randint(5, 9), rng.randint(1, 4)
            held = tuple(sorted(rng.sample(range(f), rng.randint(1, f - 1))))
            encoding = tuple(i for i in range(f) if i not in held)
            x = [[rng.uniform(-2, 2) for _ in range(f)] for _ in range(n)]
            d = [[rng.uniform(-1, 1) for _ in range(k)] for _ in range(f)]
            l1, l2 = 0.05, 0.03
            central = sparse_dictionary(x, d, encoding, held, l1, l2, tolerance=1e-12)
            central_grad = matrix(central.gradient)

            m = rng.randint(1, 3)
            cuts = sorted(rng.sample(range(1, f), m - 1)) if m > 1 else []
            bounds = [0] + cuts + [f]
            blocks = [tuple(range(bounds[i], bounds[i + 1])) for i in range(m)]
            sample_perms = [tuple(rng.sample(range(n), n)) for _ in range(m)]
            feature_perms = [tuple(rng.sample(range(len(b)), len(b))) for b in blocks]
            ends = build_feature_ends(x, d, blocks,
                                      sample_permutations=sample_perms,
                                      feature_permutations=feature_perms)
            dist = distributed_sparse(ends, encoding_features=encoding,
                                      heldout_features=held, l1_strength=l1,
                                      l2_strength=l2, tolerance=1e-12)
            self.assertTrue(close(dist.loss, central.loss, 1e-9))
            self.assertTrue(close(dist.loss, sum(dist.end_losses), 1e-12))
            canon = matrix(dist.gradient)
            for f_idx in range(f):
                for j in range(k):
                    self.assertAlmostEqual(canon[f_idx][j], central_grad[f_idx][j], delta=1e-9)
            for end, routed in zip(ends, dist.gradients):
                routed_mat = matrix(routed)
                for local_col, global_feature in enumerate(end.feature_ids):
                    for j in range(k):
                        self.assertAlmostEqual(routed_mat[local_col][j],
                                               central_grad[global_feature][j], delta=1e-9)

    def test_dict_ends_and_alias_entry_point(self):
        x = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        d = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
        ends = [
            {'samples': [[x[0][0]], [x[1][0]]], 'dictionary': [d[0]],
             'feature_ids': (0,), 'sample_ids': (0, 1)},
            {'samples': [[x[0][1], x[0][2]], [x[1][1], x[1][2]]],
             'dictionary': [d[1], d[2]], 'feature_ids': (1, 2), 'sample_ids': (0, 1)},
        ]
        dist = distributed_sparse(ends, encoding_features=(0, 1), heldout_features=(2,),
                                  l1_strength=0.01, l2_strength=0.01)
        central = sparse_dictionary(x, d, (0, 1), (2,), 0.01, 0.01)
        self.assertTrue(close(dist.loss, central.loss, 1e-12))
        self.assertIsInstance(dist.gradients[0], type(central.gradient))
        self.assertIsInstance(dist.gradients[1], type(central.gradient))


class TrainingTests(unittest.TestCase):
    def test_training_reduces_heldout_loss(self):
        rng = random.Random(31)
        n, f, k = 10, 7, 3
        held = (4, 5, 6)
        encoding = tuple(i for i in range(f) if i not in held)
        d_true = [[rng.uniform(-1, 1) for _ in range(k)] for _ in range(f)]
        c_true = [[rng.choice([0.0, 0.0, rng.uniform(-1, 1)]) for _ in range(k)] for _ in range(n)]
        x = [[sum(d_true[f][j] * c_true[r][j] for j in range(k)) for f in range(f)]
             for r in range(n)]
        d0 = [row[:] for row in d_true]
        for f_idx in held:
            d0[f_idx] = [v + rng.uniform(-0.5, 0.5) for v in d0[f_idx]]
        result = train_sparse_dictionary(x, d0, encoding, held, 0.01, 0.01,
                                         learning_rate=0.05, steps=100, tolerance=1e-12)
        self.assertLess(result.losses[-1], result.losses[0] * 0.5)
        self.assertEqual(len(result.losses), 100)


class ValidationTests(unittest.TestCase):
    def test_partition_and_role_validation(self):
        x = [[1.0, 2.0], [3.0, 4.0]]
        d = [[1.0, 0.0], [0.0, 1.0]]
        with self.assertRaises(ValueError):
            sparse_dictionary(x, d, (0,), (0, 1), 0.1, 0.1)
        end_a = SparseEnd([[1.0, 2.0]], [[1.0, 0.0], [0.0, 1.0]], feature_ids=(0, 1))
        end_b = SparseEnd([[3.0, 4.0]], [[2.0, 0.0], [0.0, 2.0]], feature_ids=(1, 2))
        with self.assertRaises(ValueError):
            distributed_sparse([end_a, end_b], encoding_features=(0,),
                               heldout_features=(1, 2), l1_strength=0.1, l2_strength=0.1)
        with self.assertRaises(ValueError):
            distributed_sparse([], encoding_features=(0,), heldout_features=(1,),
                               l1_strength=0.1, l2_strength=0.1)
        with self.assertRaises(ValueError):
            sparse_codes(x, d, (0, 1), -0.1, 0.1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
