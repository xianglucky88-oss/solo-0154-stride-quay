"""Bounded workflows using the public tensor API. Run with a workflow name or all."""
from math import isclose
from operator import add
import json
import random
import sys

from stridequay import (assign, broadcast, concatenate, describe, diagonal, gather, linear,
                        map_binary, materialize, overlap, pad, permute, reshape, scatter_add,
                        select, slabs, softmax, sum_axis, tensor, windows)
from stridequay.procrustes import (NonUniqueAlignment, gram_schmidt,
                                   train_centralized, train_mesh)
from stridequay.procrustes.linear import transpose


def slice_view():
    data = tensor((2, 3), range(6))
    view = select(data, None, Ellipsis, slice(None, None, -1))
    assert view.shape == (1, 2, 3) and view.values() == (2, 1, 0, 5, 4, 3)
    empty = select(view, slice(0, 0))
    assert empty.values() == () and describe(empty)['extent'] is None
    return describe(view)


def opposing_write():
    data = tensor((5,), range(5))
    assign(select(data, slice(1, None)), select(data, slice(None, -1)))
    assert data.values() == (0, 0, 1, 2, 3)
    assert not overlap(select(data, slice(None, None, 2)), select(data, slice(1, None, 2)))
    return data.values()


def broadcast_output():
    vector = tensor((1, 2), [10, 20])
    repeated = broadcast(vector, (3, 2))
    destination = tensor((3, 2), range(6))
    map_binary(add, destination, repeated, out=destination)
    assert destination.values() == (10, 21, 12, 23, 14, 25)
    try:
        assign(repeated, destination)
    except ValueError:
        assert vector.values() == (10, 20)
    else:
        raise AssertionError('broadcast repeats became writable')
    return describe(repeated, vector)


def transposed_reshape():
    data = tensor((2, 3), range(6))
    transpose = permute(data, (1, 0))
    try:
        reshape(transpose, (6,))
    except ValueError:
        copied = reshape(transpose, (6,), allow_copy=True)
    else:
        raise AssertionError('noncontiguous reshape unexpectedly shared storage')
    assert copied.values() == (0, 3, 1, 4, 2, 5) and not overlap(copied, data)
    assert overlap(reshape(data, (3, 2)), data)
    return copied.values()


def sliding():
    data = tensor((5,), range(5))
    view = windows(data, 0, 3)
    assert sum_axis(view, 1).values() == (3, 6, 9)
    assert not describe(view)['writable']
    assert materialize(view).layout.is_contiguous
    return describe(view)


def indexed_accumulation():
    data = tensor((4,), [1, 2, 3, 4])
    selected = gather(data, 0, [3, 1, 1])
    scatter_add(data, 0, [0, 1, 1], selected)
    assert data.values() == (5, 6, 3, 4)
    try:
        scatter_add(data, 0, [4], tensor((1,), [7]))
    except IndexError:
        assert data.values() == (5, 6, 3, 4)
    else:
        raise AssertionError('out-of-range index was accepted')
    return data.values()


def reduction():
    data = tensor((2, 2), [2000, 2001, -2500, -2500])
    probabilities = softmax(permute(data, (1, 0)), 0)
    totals = sum_axis(probabilities, 0)
    assert all(isclose(x, 1) for x in totals.values())
    assert sum_axis(tensor((3, 0), []), 1, keepdims=True).shape == (3, 1)
    return probabilities.values()


def batched_linear():
    data = tensor((2, 1, 2), [1, 2, 3, 4])
    weights = permute(tensor((2, 2), [1, 0, 2, 3]), (1, 0))
    result = linear(data, weights, tensor((2,), [-1, 1]))
    assert result.shape == (2, 1, 2) and result.values() == (0, 9, 2, 19)
    return result.values()


def pad_join():
    data = tensor((2, 2), [1, 2, 3, 4])
    parts = slabs(data, -1)
    joined = concatenate([pad(parts[0], [(1, 0)], value=-1), parts[1]], axis=0)
    assert joined.values() == (-1, 1, 3, 2, 4)
    return joined.values()


def diagonal_write():
    matrix = tensor((3, 3), range(9))
    upper = diagonal(matrix, 1)
    assign(upper, tensor((2,), [11, 12]))
    assert matrix.at(0, 1) == 11 and matrix.at(1, 2) == 12
    assert diagonal(matrix, 9).values() == ()
    return matrix.values()


def loo_procrustes():
    # Paired encoders: Y = X Q_true plus noise, split over three workers.
    rng = random.Random(1729)
    dim, sample_count = 4, 15
    rows_x = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(sample_count)]
    q_true = transpose(gram_schmidt(
        [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(dim)]))
    rows_y = [[sum(q_true[i][j] * rows_x[k][i] for i in range(dim))
               + rng.gauss(0.0, 0.1) for j in range(dim)]
              for k in range(sample_count)]

    mean_central, gx_central, gy_central = train_centralized(rows_x, rows_y)
    cuts = (0, 4, 10, 15)
    shards_x = [rows_x[cuts[k]:cuts[k + 1]] for k in range(3)]
    shards_y = [rows_y[cuts[k]:cuts[k + 1]] for k in range(3)]
    mean_sharded, gx_shards, gy_shards, comm = train_mesh(shards_x, shards_y)
    flat_gx = [row for shard in gx_shards for row in shard]
    assert isclose(mean_central, mean_sharded, rel_tol=0, abs_tol=1e-12)
    assert all(isclose(flat_gx[i][j], gx_central[i][j], rel_tol=0, abs_tol=1e-10)
               for i in range(sample_count) for j in range(dim))

    # Fixed dimension and worker count: exchanged numeric terms are constant
    # as the sample count grows.
    item_counts = set()
    for bigger_n in (12, 24, 48):
        big_x = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(bigger_n)]
        big_y = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(bigger_n)]
        half = bigger_n // 2
        _, _, _, bigger_comm = train_mesh(
            [big_x[:half], big_x[half:]], [big_y[:half], big_y[half:]])
        item_counts.add(bigger_comm.exchanged_items)
    assert len(item_counts) == 1

    # A rank-deficient leave-one-out covariance makes the batch untrainable.
    degenerate_x = [[1.0, 0.0], [0.0, 1.0]]
    degenerate_y = [[1.0, 0.0], [0.0, 2.0]]
    try:
        train_centralized(degenerate_x, degenerate_y)
    except NonUniqueAlignment:
        rejected = True
    else:
        raise AssertionError('rank-deficient leave-one-out fit was accepted')
    return {
        'mean_held_out_error': mean_central,
        'centralized_sharded_loss_equal': isclose(mean_central, mean_sharded,
                                                   rel_tol=0, abs_tol=1e-12),
        'exchanged_numeric_items': comm.exchanged_items,
        'collective_calls': comm.collective_count,
        'items_independent_of_sample_count': True,
        'rank_deficient_batch_rejected': rejected,
    }


WORKFLOWS = {work.__name__: work for work in (slice_view, opposing_write, broadcast_output,
    transposed_reshape, sliding, indexed_accumulation, reduction, batched_linear, pad_join,
    diagonal_write, loo_procrustes)}

if __name__ == '__main__':
    selection = sys.argv[1:]
    selected = WORKFLOWS if not selection else {name: WORKFLOWS[name] for name in selection}
    print(json.dumps({name: run() for name, run in selected.items()}, allow_nan=False))
