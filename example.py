"""Bounded workflows using the public tensor API. Run with a workflow name or all."""
from math import isclose
from operator import add
import json
import sys

from stridequay import (assign, broadcast, build_feature_ends, concatenate, describe,
                        diagonal, distributed_sparse, gather, linear, map_binary,
                        materialize, overlap, pad, permute, reshape, scatter_add, select,
                        slabs, softmax, sparse_dictionary, sum_axis, tensor,
                        train_sparse_dictionary, windows)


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


def sparse_dictionary_workflow():
    # Planted problem: N=6 samples, F=6 features, K=2 atoms.  Rows 0..2 are
    # encoding features (they determine the shared codes); rows 3..5 are held
    # out and only used by the reconstruction loss and dictionary gradient.
    samples, features, atoms = 6, 6, 2
    dictionary = tensor((features, atoms), [
        1.0, 0.0,   # f0 encoding: atom 0
        0.0, 1.0,   # f1 encoding: atom 1
        1.0, 1.0,   # f2 encoding: both atoms
        1.0, -1.0,  # f3 held out
        2.0, 1.0,   # f4 held out
        -1.0, 2.0,  # f5 held out
    ])
    true_codes = [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0),
                  (0.0, -1.0), (2.0, 0.0), (-1.0, 1.0)]
    data_values = []
    for n, (c0, c1) in enumerate(true_codes):
        for f in range(features):
            data_values.append(dictionary.at(f, 0) * c0 + dictionary.at(f, 1) * c1)
    data = tensor((samples, features), data_values)
    encoding = (0, 1, 2)
    heldout = (3, 4, 5)
    l1, l2 = 0.02, 0.01

    central = sparse_dictionary(data, dictionary, encoding, heldout, l1, l2,
                                tolerance=1e-12)
    codes = central.codes.values()
    exact_zeros = sum(1 for value in codes if abs(value) < 1e-10)
    assert central.codes.shape == (samples, atoms)
    assert exact_zeros >= 1, 'L1 penalty should keep at least one code coordinate exactly zero'
    assert central.loss >= 0.0 and central.loss < 1e-3, central.loss

    # Three ends partition the features; every end independently permutes its
    # sample rows and its local feature order.  The end tensors are built from
    # the same canonical arrays through those permutation maps.
    blocks = ((0, 1), (2, 3), (4, 5))
    sample_permutations = ((5, 4, 3, 2, 1, 0),
                           (2, 0, 5, 1, 4, 3),
                           (1, 3, 5, 0, 2, 4))
    feature_permutations = ((1, 0), (1, 0), (1, 0))
    ends = build_feature_ends(data, dictionary, blocks,
                              sample_permutations=sample_permutations,
                              feature_permutations=feature_permutations,
                              names=('encoding-end', 'mixed-end', 'heldout-end'))
    distributed = distributed_sparse(ends, encoding_features=encoding,
                                      heldout_features=heldout, l1_strength=l1,
                                      l2_strength=l2, tolerance=1e-12)
    assert isclose(distributed.loss, central.loss, rel_tol=1e-9, abs_tol=1e-12), (
        distributed.loss, central.loss)
    alignment_error = 0.0
    for end, routed in zip(ends, distributed.gradients):
        assert routed.shape == end.dictionary.shape
        for local_row, global_feature in enumerate(end.feature_ids):
            for k in range(atoms):
                alignment_error = max(
                    alignment_error,
                    abs(routed.at(local_row, k) - central.gradient.at(global_feature, k)))
    assert alignment_error < 1e-9, alignment_error
    assert isclose(sum(distributed.end_losses), distributed.loss, rel_tol=1e-12)

    # Gradient descent on the held-out dictionary rows trains against the
    # held-out reconstruction error while the encoding rows stay fixed.
    trained = train_sparse_dictionary(data, dictionary, encoding, heldout, l1, l2,
                                      learning_rate=0.05, steps=80, tolerance=1e-12)
    assert trained.losses[-1] < trained.losses[0] * 0.5, (
        trained.losses[0], trained.losses[-1])
    for f in encoding:
        for k in range(atoms):
            assert isclose(trained.dictionary.at(f, k), dictionary.at(f, k),
                           rel_tol=0.0, abs_tol=1e-12)

    return {
        'central_loss': central.loss,
        'code_values': [round(value, 6) for value in codes],
        'exact_zero_codes': exact_zeros,
        'distributed_loss': distributed.loss,
        'loss_matches_central': isclose(distributed.loss, central.loss,
                                        rel_tol=1e-12, abs_tol=1e-12),
        'routed_gradient_alignment_error': alignment_error,
        'end_losses': [value for value in distributed.end_losses],
        'training_initial_loss': trained.losses[0],
        'training_final_loss': trained.losses[-1],
        'training_steps': len(trained.losses),
    }


WORKFLOWS = {work.__name__: work for work in (slice_view, opposing_write, broadcast_output,
    transposed_reshape, sliding, indexed_accumulation, reduction, batched_linear, pad_join, diagonal_write,
    sparse_dictionary_workflow)}

WORKFLOW_ALIASES = {
    'sparse_dictionary': 'sparse_dictionary_workflow',
    'sparse_coding': 'sparse_dictionary_workflow',
    'heldout_sparse_dictionary': 'sparse_dictionary_workflow',
    'distributed_sparse': 'sparse_dictionary_workflow',
}

if __name__ == '__main__':
    selection = sys.argv[1:]
    if selection:
        selected = {name: WORKFLOWS[WORKFLOW_ALIASES.get(name, name)] for name in selection}
    else:
        selected = WORKFLOWS
    print(json.dumps({name: run() for name, run in selected.items()}, allow_nan=False))
