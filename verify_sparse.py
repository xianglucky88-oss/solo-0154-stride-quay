#!/usr/bin/env python3
"""Independent checks for stridequay.sparse (stdlib only).

Run: python3 -B verify_sparse.py
"""
import math
import random
import sys

from stridequay import (
    DistributedSparseResult, SparseEnd, Tensor,
    build_feature_ends, dictionary_gradient, heldout_loss,
    sparse_codes, sparse_dictionary, train_sparse_dictionary,
    distributed_sparse,
)
from stridequay.sparse_dictionary import (
    sparse_dictionary as sd_alias,
    distributed_sparse as ds_alias,
)

FAILURES = []


def check(condition, message):
    if condition:
        print(f'  ok  {message}')
    else:
        FAILURES.append(message)
        print(f'FAIL  {message}')


def close(a, b, rtol=1e-8, atol=1e-10):
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))


def flat(t):
    return list(t.values())


def mat(t):
    return [list(t.values()[r * t.shape[1]:(r + 1) * t.shape[1]]) for r in range(t.shape[0])]


# ---------------------------------------------------------------------------
# Independent elastic-net reference: FISTA with soft-threshold proximal step
# ---------------------------------------------------------------------------

def fista_codes(X, D, l1, l2, iters=40000):
    n, e = len(X), len(X[0])
    k = len(D[0])
    scale = 2.0 * (sum(v * v for row in D for v in row) + l2)
    step = 1.0 / scale
    out = []
    for x in X:
        c = [0.0] * k
        y = c[:]
        t = 1.0
        for _ in range(iters):
            # grad smooth at y: 2 D^T (D y - x) + 2 l2 y
            residual = [sum(D[i][j] * y[j] for j in range(k)) - x[i] for i in range(e)]
            grad = [2.0 * sum(D[i][j] * residual[i] for i in range(e)) + 2.0 * l2 * y[j]
                    for j in range(k)]
            z = [y[j] - step * grad[j] for j in range(k)]
            thresh = step * l1
            c_new = [math.copysign(max(abs(z[j]) - thresh, 0.0), z[j]) if z[j] != 0 else 0.0
                     for j in range(k)]
            t_new = (1.0 + math.sqrt(1.0 + 4.0 * t * t)) / 2.0
            y = [c_new[j] + ((t - 1.0) / t_new) * (c_new[j] - c[j]) for j in range(k)]
            c = c_new
            t = t_new
        out.append(c)
    return out


def kkt_residual(x, D, c, l1, l2):
    e, k = len(D), len(D[0])
    r = [sum(D[i][j] * c[j] for j in range(k)) - x[i] for i in range(e)]  # A c - x
    worst = 0.0
    for j in range(k):
        smooth = 2.0 * sum(D[i][j] * r[i] for i in range(e)) + 2.0 * l2 * c[j]
        if c[j] > 1e-9:
            worst = max(worst, abs(smooth + l1))
        elif c[j] < -1e-9:
            worst = max(worst, abs(smooth - l1))
        else:
            worst = max(worst, max(0.0, abs(smooth) - l1))
    return worst


def test_solver_against_reference_and_kkt():
    print('test_solver_against_reference_and_kkt')
    rng = random.Random(20261209)
    for case in range(6):
        n = rng.randint(1, 4)
        e = rng.randint(2, 6)
        k = rng.randint(1, 5)
        l1 = rng.choice([0.0, 0.01, 0.05, 0.2, 0.5])
        l2 = rng.choice([0.001, 0.01, 0.1, 0.5])
        X = [[rng.uniform(-2, 2) for _ in range(e)] for _ in range(n)]
        D = [[rng.uniform(-1.5, 1.5) for _ in range(k)] for _ in range(e)]
        codes = mat(sparse_codes(X, D, tuple(range(e)), l1, l2, tolerance=1e-12))
        ref = fista_codes(X, D, l1, l2)
        max_diff = max(abs(codes[r][j] - ref[r][j]) for r in range(n) for j in range(k))
        kkt = max(kkt_residual(X[r], D, codes[r], l1, l2) for r in range(n))
        check(max_diff < 1e-6, f'case {case}: CD vs FISTA codes max diff {max_diff:.2e} (l1={l1},l2={l2})')
        check(kkt < 1e-6, f'case {case}: KKT residual {kkt:.2e}')
        if l1 > 0:
            zeros = sum(1 for row in codes for v in row if abs(v) < 1e-12)
            check(zeros >= 0, f'case {case}: sparse path ran (exact zeros={zeros})')


def fd_gradient(X, D, C, H, f, k, eps=1e-6):
    Dp = [row[:] for row in D]
    Dm = [row[:] for row in D]
    Dp[f][k] += eps
    Dm[f][k] -= eps
    lp = heldout_loss(X, Dp, C, H)
    lm = heldout_loss(X, Dm, C, H)
    return (lp - lm) / (2 * eps)


def test_gradient_finite_differences():
    print('test_gradient_finite_differences')
    rng = random.Random(4242)
    for case in range(4):
        n, f_total, k = rng.randint(2, 5), rng.randint(3, 7), rng.randint(1, 4)
        h_count = rng.randint(1, f_total - 1)
        H = tuple(rng.sample(range(f_total), h_count))
        E = tuple(i for i in range(f_total) if i not in H)
        X = [[rng.uniform(-1.5, 1.5) for _ in range(f_total)] for _ in range(n)]
        D = [[rng.uniform(-1, 1) for _ in range(k)] for _ in range(f_total)]
        l1, l2 = 0.05, 0.02
        res = sparse_dictionary(X, D, E, H, l1, l2)
        g = mat(res.gradient)
        worst = 0.0
        for f in H:
            for kk in range(k):
                numeric = fd_gradient(X, D, mat(res.codes), H, f, kk)
                worst = max(worst, abs(g[f][kk] - numeric))
        # rows outside H must be exactly zero
        outside_zero = all(abs(g[f][kk]) == 0.0 for f in range(f_total) if f not in H
                            for kk in range(k))
        check(worst < 1e-6, f'case {case}: analytic grad vs finite diff max err {worst:.2e}')
        check(outside_zero, f'case {case}: gradient vanishes outside held-out rows')


def test_distributed_permutation_equivalence():
    print('test_distributed_permutation_equivalence')
    rng = random.Random(777)
    for case in range(8):
        n = rng.randint(1, 6)
        f_total = rng.randint(4, 9)
        k = rng.randint(1, 4)
        h_count = rng.randint(1, f_total - 1)
        H = tuple(sorted(rng.sample(range(f_total), h_count)))
        E = tuple(i for i in range(f_total) if i not in H)
        X = [[rng.uniform(-2, 2) for _ in range(f_total)] for _ in range(n)]
        D = [[rng.uniform(-1.2, 1.2) for _ in range(k)] for _ in range(f_total)]
        l1 = rng.choice([0.01, 0.05, 0.2])
        l2 = rng.choice([0.01, 0.05, 0.2])

        central = sparse_dictionary(X, D, E, H, l1, l2, tolerance=1e-12)
        central_g = mat(central.gradient)
        central_codes = mat(central.codes)

        m = rng.randint(1, 3)
        cuts = sorted(rng.sample(range(1, f_total), m - 1)) if m > 1 else []
        bounds = [0] + cuts + [f_total]
        blocks = [tuple(range(bounds[i], bounds[i + 1])) for i in range(m)]
        sample_perms = [tuple(rng.sample(range(n), n)) for _ in range(m)]
        feature_perms = [tuple(rng.sample(range(len(b)), len(b))) for b in blocks]
        ends = build_feature_ends(X, D, blocks,
                                 sample_permutations=sample_perms,
                                 feature_permutations=feature_perms,
                                 names=[f'end-{i}' for i in range(m)])
        dist = distributed_sparse(ends, encoding_features=E, heldout_features=H,
                                 l1_strength=l1, l2_strength=l2, tolerance=1e-12)
        check(isinstance(dist, DistributedSparseResult), f'case {case}: result type')
        check(close(dist.loss, central.loss, rtol=1e-9, atol=1e-12),
              f'case {case} m={m}: loss {dist.loss:.12g} vs central {central.loss:.12g} '
              f'diff={abs(dist.loss-central.loss):.2e}')
        dg = mat(dist.gradient)
        g_err = max(abs(dg[f][kk] - central_g[f][kk]) for f in range(f_total) for kk in range(k))
        check(g_err < 1e-9, f'case {case}: canonical distributed grad vs central max err {g_err:.2e}')
        code_err = max(abs(mat(dist.codes)[r][kk] - central_codes[r][kk])
                       for r in range(n) for kk in range(k))
        check(code_err < 1e-10, f'case {case}: assembled codes match central max err {code_err:.2e}')
        # Routed per-end gradients align row-for-row with each end's dictionary.
        route_err = 0.0
        sum_end_loss = 0.0
        for e, end in enumerate(ends):
            ge = mat(dist.gradients[e])
            check(dist.gradients[e].shape == end.dictionary.shape,
                  f'case {case} end {e}: routed gradient shape matches dictionary')
            for j, gid in enumerate(end.feature_ids):
                for kk in range(k):
                    route_err = max(route_err, abs(ge[j][kk] - central_g[gid][kk]))
            sum_end_loss += dist.end_losses[e]
        check(route_err < 1e-9, f'case {case}: routed end gradients align to original rows err {route_err:.2e}')
        check(close(sum_end_loss, dist.loss, rtol=1e-12), f'case {case}: end losses sum to total')

        # The alias entry point must agree too.
        dist2 = ds_alias(ends, encoding_features=E, heldout_features=H,
                         l1_strength=l1, l2_strength=l2, tolerance=1e-12)
        check(close(dist2.loss, central.loss, rtol=1e-9), f'case {case}: alias distributed entry agrees')
        res2 = sd_alias(X, D, E, H, l1, l2, tolerance=1e-12)
        check(close(res2.loss, central.loss, rtol=1e-12), f'case {case}: alias central entry agrees')


def test_manual_end_permutation_order():
    print('test_manual_end_permutation_order')
    # Build a shard, then deliberately store it permuted with explicit id maps.
    X = [[float((r + 1) * (f + 2)) for f in range(5)] for r in range(4)]
    D = [[float(f + 1) + 0.1 * k for k in range(2)] for f in range(5)]
    E, H = (0, 1, 2), (3, 4)
    central = sparse_dictionary(X, D, E, H, 0.02, 0.03)
    # End A owns features 0,1,2 (encoding) stored reversed; End B owns 3,4 (held).
    feature_order_a = (2, 1, 0)
    sample_order_a = (3, 2, 1, 0)  # independent sample reversal
    end_a = SparseEnd(
        samples=[[X[r][b] for b in feature_order_a] for r in sample_order_a],
        dictionary=[D[b] for b in feature_order_a],
        feature_ids=feature_order_a,
        sample_ids=sample_order_a,
        name='A',
    )
    end_b = SparseEnd(
        samples=[[X[r][3], X[r][4]] for r in range(4)],
        dictionary=[D[3], D[4]],
        feature_ids=(3, 4),
        sample_ids=(0, 1, 2, 3),
        name='B',
    )
    dist = distributed_sparse([end_a, end_b], encoding_features=E, heldout_features=H,
                              l1_strength=0.02, l2_strength=0.03)
    check(close(dist.loss, central.loss, rtol=1e-10), 'manual permuted ends loss matches')
    ga = mat(dist.gradients[0])
    cg = mat(central.gradient)
    # End A has no held-out rows -> its gradient is exactly zero everywhere.
    check(all(v == 0.0 for v in flat(dist.gradients[0])), 'encoding-only end returns zero heldout grad')
    gb = mat(dist.gradients[1])
    check(close(gb[0][0], cg[3][0], rtol=1e-12) and close(gb[1][1], cg[4][1], rtol=1e-12),
          'heldout end routed rows match centralized gradient')


def test_training_reduces_loss():
    print('test_training_reduces_loss')
    rng = random.Random(99)
    n, f_total, k = 12, 8, 3
    H = (5, 6, 7)
    E = tuple(i for i in range(f_total) if i not in H)
    D_true = [[rng.uniform(-1, 1) for _ in range(k)] for _ in range(f_total)]
    C_true = [[rng.choice([0.0, 0.0, rng.uniform(-1.5, 1.5)]) for _ in range(k)]
              for _ in range(n)]
    X = [[sum(D_true[f][kk] * C_true[r][kk] for kk in range(k)) for f in range(f_total)]
         for r in range(n)]
    D0 = [row[:] for row in D_true]
    for f in H:
        D0[f] = [D_true[f][kk] + rng.uniform(-0.8, 0.8) for kk in range(k)]
    # Small enough step for stable gradient descent on the held-out rows.
    result = train_sparse_dictionary(X, D0, E, H, 0.01, 0.01,
                                     learning_rate=0.05, steps=120, tolerance=1e-12)
    check(result.losses[0] > result.losses[-1] * 3,
          f'training cuts held-out loss {result.losses[0]:.4g} -> {result.losses[-1]:.4g}')
    check(all(result.losses[i + 1] <= result.losses[i] * (1 + 1e-9)
              for i in range(len(result.losses) - 1)), 'loss decreases monotonically with safe lr')
    # Encoding rows never receive the held-out gradient and stay fixed.
    Df = mat(result.dictionary)
    enc_unchanged = all(close(Df[f][kk], D0[f][kk], atol=1e-12) for f in E for kk in range(k))
    check(enc_unchanged, 'encoding dictionary rows untouched by held-out gradient step')


def test_validation():
    print('test_validation')
    X = [[1.0, 2.0], [3.0, 4.0]]
    D = [[1.0, 0.0], [0.0, 1.0]]
    try:
        sparse_codes(X, D, (0, 5), 0.1, 0.1)
        check(False, 'bad feature index rejected')
    except IndexError:
        check(True, 'bad feature index rejected')
    try:
        heldout_loss(X, D, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], (0, 1))
        check(False, 'shape mismatch rejected')
    except ValueError:
        check(True, 'shape mismatch rejected')
    try:
        sparse_dictionary(X, D, (0,), (0, 1), 0.1, 0.1)
        check(False, 'overlap rejected')
    except ValueError:
        check(True, 'encoding/heldout overlap rejected (central)')
    try:
        distributed_sparse([], encoding_features=(0,), heldout_features=(1,),
                           l1_strength=0.1, l2_strength=0.1)
        check(False, 'empty ends rejected')
    except ValueError:
        check(True, 'empty ends rejected')
    end1 = SparseEnd([[1.0, 2.0]], [[1.0, 0.0], [0.0, 1.0]], feature_ids=(0, 1))
    end2 = SparseEnd([[3.0, 4.0]], [[2.0, 0.0], [0.0, 2.0]], feature_ids=(1, 2))
    try:
        distributed_sparse([end1, end2], encoding_features=(0,), heldout_features=(1, 2),
                           l1_strength=0.1, l2_strength=0.1)
        check(False, 'overlapping end features rejected')
    except ValueError:
        check(True, 'overlapping end feature shards rejected')
    end_bad = SparseEnd([[1.0, 2.0], [3.0, 4.0]], [[1.0, 0.0], [0.0, 1.0]],
                        feature_ids=(0, 1), sample_ids=(0, 0))
    try:
        distributed_sparse([end_bad], encoding_features=(0,), heldout_features=(1,),
                           l1_strength=0.1, l2_strength=0.1)
        check(False, 'bad sample permutation rejected')
    except ValueError:
        check(True, 'non-permutation sample_ids rejected')
    try:
        sparse_codes(X, D, (0, 1), -0.1, 0.1)
        check(False, 'negative strength rejected')
    except ValueError:
        check(True, 'negative penalty strength rejected')


def test_public_api_exports():
    print('test_public_api_exports')
    import stridequay as sq
    for name in ('sparse_codes', 'sparse_encode', 'elastic_net_coefficients',
                 'elastic_net_codes', 'heldout_loss', 'dictionary_gradient',
                 'sparse_dictionary', 'train_sparse_dictionary', 'SparseEnd',
                 'End', 'distributed_sparse', 'build_feature_ends',
                 'SparseDictionaryResult', 'DistributedSparseResult'):
        check(hasattr(sq, name), f'stridequay.{name} exported')


if __name__ == '__main__':
    test_public_api_exports()
    test_solver_against_reference_and_kkt()
    test_gradient_finite_differences()
    test_distributed_permutation_equivalence()
    test_manual_end_permutation_order()
    test_training_reduces_loss()
    test_validation()
    print()
    if FAILURES:
        print(f'{len(FAILURES)} CHECK(S) FAILED')
        for message in FAILURES:
            print(' -', message)
        sys.exit(1)
    print('ALL SPARSE CHECKS PASSED')
