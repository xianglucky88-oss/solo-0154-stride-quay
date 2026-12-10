"""Verification for sharded leave-one-out Procrustes training.

Run from the repository root:

    python3 -B tests/test_procrustes.py
"""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stridequay.procrustes import (NonUniqueAlignment, gram_schmidt,
                                   jacobi_svd, train_centralized, train_mesh)
from stridequay.procrustes.linear import matmul, transpose
from stridequay import tensor


def random_orthogonal(rng, dim):
    columns = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(dim)]
    basis = gram_schmidt(columns)
    return transpose(basis)


def random_batch(rng, n, d):
    x_rows = [[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(n)]
    q_true = random_orthogonal(rng, d)
    y_rows = [matvec_qt(q_true, row) for row in x_rows]
    for row in y_rows:
        for j in range(d):
            row[j] += rng.gauss(0.0, 0.1)
    return x_rows, y_rows


def matvec_qt(q_matrix, vector):
    # y = x Q_true, so each y row is x^T Q built as Q^T x.
    return [sum(q_matrix[i][j] * vector[i] for i in range(len(vector)))
            for j in range(len(vector))]


def central_loss(rows_x, rows_y, tol=1e-12):
    mean_error, _, _ = train_centralized(rows_x, rows_y, tol=tol)
    return mean_error


class JacobiSVDTests(unittest.TestCase):
    def test_reconstruction_and_orthogonality(self):
        rng = random.Random(7)
        for dim in range(1, 6):
            matrix = [[rng.gauss(0.0, 1.0) for _ in range(dim)]
                      for _ in range(dim)]
            u_matrix, sigmas, vt = jacobi_svd(matrix)
            reconstructed = matmul(
                [[u_matrix[i][k] * sigmas[k] for k in range(dim)]
                 for i in range(dim)], vt)
            for i in range(dim):
                for j in range(dim):
                    self.assertAlmostEqual(reconstructed[i][j], matrix[i][j],
                                           places=10)
            uut = matmul(transpose(u_matrix), u_matrix)
            vvt = matmul(vt, transpose(vt))
            for i in range(dim):
                for j in range(dim):
                    expected = 1.0 if i == j else 0.0
                    self.assertAlmostEqual(uut[i][j], expected, places=12)
                    self.assertAlmostEqual(vvt[i][j], expected, places=12)
            self.assertEqual(sigmas, sorted(sigmas, reverse=True))

    def test_known_singular_values(self):
        matrix = [[3.0, 0.0], [0.0, -2.0]]
        _, sigmas, _ = jacobi_svd(matrix)
        self.assertAlmostEqual(sigmas[0], 3.0, places=12)
        self.assertAlmostEqual(sigmas[1], 2.0, places=12)


class GradientTests(unittest.TestCase):
    def _numerical_gradient(self, rows_x, rows_y, epsilon=1e-6):
        grad_x = [[0.0] * len(rows_x[0]) for _ in rows_x]
        grad_y = [[0.0] * len(rows_y[0]) for _ in rows_y]
        for rows, grad in ((rows_x, grad_x), (rows_y, grad_y)):
            for i, row in enumerate(rows):
                for j in range(len(row)):
                    saved = row[j]
                    row[j] = saved + epsilon
                    plus = central_loss(rows_x, rows_y)
                    row[j] = saved - epsilon
                    minus = central_loss(rows_x, rows_y)
                    row[j] = saved
                    grad[i][j] = (plus - minus) / (2.0 * epsilon)
        return grad_x, grad_y

    def test_matches_finite_differences(self):
        rng = random.Random(11)
        for dim in (2, 3, 4):
            n = dim + 4
            rows_x, rows_y = random_batch(rng, n, dim)
            _, grad_x, grad_y = train_centralized(rows_x, rows_y)
            num_gx, num_gy = self._numerical_gradient(rows_x, rows_y)
            scale_x = max(1.0, max(abs(v) for row in num_gx for v in row))
            scale_y = max(1.0, max(abs(v) for row in num_gy for v in row))
            for i in range(n):
                for j in range(dim):
                    self.assertLess(abs(grad_x[i][j] - num_gx[i][j]),
                                    1e-5 * scale_x,
                                    f'dim={dim} gx[{i}][{j}]')
                    self.assertLess(abs(grad_y[i][j] - num_gy[i][j]),
                                    1e-5 * scale_y,
                                    f'dim={dim} gy[{i}][{j}]')

    def test_repeated_singular_values_still_differentiable(self):
        # Symmetric singular-value spectrum (s1 = s2) must remain trainable:
        # the polar factor is smooth at full rank, only exact rank loss is not.
        rows_x = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 2.0]]
        rows_y = [[0.8, 0.3], [-0.2, 1.1], [0.7, 1.3], [-1.1, 1.9]]
        mean_error, grad_x, grad_y = train_centralized(rows_x, rows_y)
        num_gx, num_gy = self._numerical_gradient(rows_x, rows_y,
                                                  epsilon=1e-7)
        for i in range(4):
            for j in range(2):
                self.assertLess(abs(grad_x[i][j] - num_gx[i][j]), 1e-5)
                self.assertLess(abs(grad_y[i][j] - num_gy[i][j]), 1e-5)
        self.assertGreater(mean_error, 0.0)


class ShardingTests(unittest.TestCase):
    def test_sharded_equals_centralized(self):
        rng = random.Random(23)
        dim = 4
        rows_x, rows_y = random_batch(rng, 12, dim)
        mean_c, gx_c, gy_c = train_centralized(rows_x, rows_y)
        cut = (0, 3, 7, 12)
        shards_x = [rows_x[cut[k]:cut[k + 1]] for k in range(3)]
        shards_y = [rows_y[cut[k]:cut[k + 1]] for k in range(3)]
        mean_s, gx_shards, gy_shards, comm = train_mesh(shards_x, shards_y)
        self.assertAlmostEqual(mean_s, mean_c, places=12)
        flat_gx = [row for shard in gx_shards for row in shard]
        flat_gy = [row for shard in gy_shards for row in shard]
        for i in range(12):
            for j in range(4):
                self.assertAlmostEqual(flat_gx[i][j], gx_c[i][j], places=12)
                self.assertAlmostEqual(flat_gy[i][j], gy_c[i][j], places=12)
        # Two d*d matrices, three scalar norm/error sums, one uniqueness flag:
        # the count depends on d only, never on the sample count.
        self.assertEqual(comm.exchanged_items, 2 * (dim ** 2) + 3 + 1)
        self.assertEqual(comm.collective_count, 6)

    def test_communication_does_not_grow_with_sample_count(self):
        rng = random.Random(31)
        counts = {}
        for n in (8, 16, 32):
            rows_x, rows_y = random_batch(rng, n, 3)
            half = n // 2
            _, _, _, comm = train_mesh(
                [rows_x[:half], rows_x[half:]],
                [rows_y[:half], rows_y[half:]])
            counts[n] = comm.exchanged_items
        self.assertEqual(len(set(counts.values())), 1)

    def test_permutation_invariant(self):
        rng = random.Random(41)
        rows_x, rows_y = random_batch(rng, 10, 3)
        mean_c, gx_c, gy_c = train_centralized(rows_x, rows_y)
        order = list(range(10))
        rng.shuffle(order)
        px = [rows_x[i] for i in order]
        py = [rows_y[i] for i in order]
        mean_p, gx_p, gy_p = train_centralized(px, py)
        self.assertAlmostEqual(mean_c, mean_p, places=12)
        for new_index, old_index in enumerate(order):
            for j in range(3):
                self.assertAlmostEqual(gx_p[new_index][j], gx_c[old_index][j],
                                       places=12)
                self.assertAlmostEqual(gy_p[new_index][j], gy_c[old_index][j],
                                       places=12)

    def test_stridequay_tensor_inputs(self):
        rng = random.Random(43)
        rows_x, rows_y = random_batch(rng, 7, 2)
        flat_x = [value for row in rows_x for value in row]
        flat_y = [value for row in rows_y for value in row]
        mean_list, gx_list, gy_list = train_centralized(rows_x, rows_y)
        mean_tensor, gx_tensor, gy_tensor = train_centralized(
            tensor((7, 2), flat_x), tensor((7, 2), flat_y))
        self.assertAlmostEqual(mean_list, mean_tensor, places=14)
        for i in range(7):
            for j in range(2):
                self.assertAlmostEqual(gx_tensor[i][j], gx_list[i][j], places=12)
                self.assertAlmostEqual(gy_tensor[i][j], gy_list[i][j], places=12)


class DegeneracyTests(unittest.TestCase):
    def test_dimension_one_rejected(self):
        with self.assertRaises(ValueError):
            train_centralized([[1.0], [2.0]], [[1.0], [1.0]])

    def test_rank_deficient_leave_one_out_rejected(self):
        # In 2D, two samples make every LOO cross-covariance a rank-1 matrix.
        rows_x = [[1.0, 0.0], [0.0, 1.0]]
        rows_y = [[1.0, 0.0], [0.0, 2.0]]
        with self.assertRaises(NonUniqueAlignment):
            train_centralized(rows_x, rows_y)
        with self.assertRaises(NonUniqueAlignment):
            train_mesh([[rows_x[0]], [rows_x[1]]],
                       [[rows_y[0]], [rows_y[1]]])

    def test_dependent_sample_inside_batch_rejected(self):
        # n = d+1: dropping the fourth sample leaves three x rows spanning a
        # 2D plane, so that leave-one-out cross-covariance is rank-deficient.
        rows_x = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0],
                  [0.0, 0.0, 1.0]]
        rows_y = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0],
                  [0.0, 0.0, 1.0]]
        with self.assertRaises(NonUniqueAlignment):
            train_centralized(rows_x, rows_y)

    def test_shard_flags_propagate_to_whole_batch(self):
        rng = random.Random(53)
        rows_x, rows_y = random_batch(rng, 10, 3)
        # Collapse the third dimension for all but one sample. Dropping that
        # lone sample then gives a rank-2 leave-one-out covariance.
        for i in range(9):
            rows_x[i][2] = 0.0
            rows_y[i][2] = 0.0
        shards_x = [rows_x[:3], rows_x[3:6], rows_x[6:]]
        shards_y = [rows_y[:3], rows_y[3:6], rows_y[6:]]
        with self.assertRaises(NonUniqueAlignment):
            train_mesh(shards_x, shards_y)


if __name__ == '__main__':
    unittest.main(verbosity=2)
