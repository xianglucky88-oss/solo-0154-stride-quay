"""Bounded workflows using the public tensor API. Run with a workflow name or all."""
from math import isclose
from operator import add
import json
import sys

from stridequay import (Partition, assign, broadcast, concatenate, describe, diagonal, fit,
                        gather, linear, map_binary, materialize, overlap, pad, permute,
                        reshape, scatter_add, score, select, slabs, softmax, sum_axis, tensor,
                        windows)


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


def federated_ridge():
    samples = ('s0', 's1', 's2', 's3', 's4')
    features = ('f1', 'f2', 'f3', 'f4')
    rows = ([1, 2, 3, 4], [2, 1, 0, 1], [0, 3, 1, 2], [1, 0, 2, 0], [3, 1, -1, 2])
    targets = {'s0': 5, 's1': 3, 's2': 4, 's3': 2, 's4': 7}
    weights = {'s0': 1, 's1': 2, 's2': 1, 's3': 1, 's4': 1.5}

    def block(columns, feature_ids, order):
        values = [rows[position][column] for position in order for column in columns]
        return Partition(tensor((len(order), len(columns)), values),
                         tuple(feature_ids), tuple(samples[position] for position in order))

    # A central fit sees every feature in one block.
    central = fit(block(range(4), features, range(5)), targets, weights, penalty=1.0)
    # Each party reorders its own rows and columns independently.
    split = fit([block([1, 0], (features[1], features[0]), (3, 1, 4, 0, 2)),
                 block([3, 2], (features[3], features[2]), (2, 4, 1, 3, 0))],
                targets, weights, penalty=1.0)
    assert central.intercept == split.intercept
    assert central.coefficients == split.coefficients

    # A fresh batch's features are re-partitioned; scores stay tied to samples.
    batch = ([10, 20, 30, 40], [1, 2, 3, 4], [4, 3, 2, 1])
    new_samples = ('t0', 't1', 't2')

    def new_block(columns, feature_ids, order):
        values = [batch[position][column] for position in order for column in columns]
        return Partition(tensor((3, len(columns)), values),
                         tuple(feature_ids), tuple(new_samples[position] for position in order))

    central_scores = score(central, new_block(range(4), features, (0, 1, 2)))
    repartitioned = score(split, [new_block([1, 3], (features[1], features[3]), (2, 0, 1)),
                                  new_block([2, 0], (features[2], features[0]), (1, 2, 0))],
                          order=new_samples)
    assert [central_scores[sample] for sample in new_samples] == list(repartitioned)
    assert repartitioned['t1'] == central_scores['t1']
    return {'intercept': central.intercept,
            'coefficients': {name: central.coefficients[name] for name in features},
            'scores': {sample: repartitioned[sample] for sample in new_samples}}


WORKFLOWS = {work.__name__: work for work in (slice_view, opposing_write, broadcast_output,
    transposed_reshape, sliding, indexed_accumulation, reduction, batched_linear, pad_join, diagonal_write, federated_ridge)}

if __name__ == '__main__':
    selection = sys.argv[1:]
    selected = WORKFLOWS if not selection else {name: WORKFLOWS[name] for name in selection}
    print(json.dumps({name: run() for name, run in selected.items()}, allow_nan=False))
