"""Bounded workflows using the public tensor API. Run with a workflow name or all."""
from math import isclose
from operator import add
import json
import sys

from stridequay import (assign, broadcast, concatenate, describe, diagonal, gather, linear,
                        map_binary, materialize, overlap, pad, permute, reshape, scatter_add,
                        select, slabs, softmax, sum_axis, tensor, windows)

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


def beam_distributed():
    """Distributed complex beamforming learned from per-endpoint calibration frames.

    Runs the full invariant demo (closed-form constrained weights, reference
    reconstruction MSE, finite-difference-checked spectrum gradients,
    partition equivalence and frame-count-independent exchange) and returns a
    compact JSON-safe summary.  Implementation: ``stridequay.beamforming``;
    detailed report: ``beam_example.py``.
    """
    import beam_example

    report = beam_example.run_demo()
    assert report["all_passed"], report["failures"]
    checks = report["checks"]
    fd_detail = checks["gradients_match_finite_differences"]["detail"]
    recon_detail = checks["reconstruction_mse"]["detail"]
    partition_summary = {}
    for mode, detail in report["partitions"].items():
        partition_summary[mode] = {
            key: detail[key] for key in (
                "passed", "weight_max_diff", "grad_calibration_max_diff",
                "grad_mixed_max_diff", "mse_abs_diff", "local_slice_max_diff",
                "comm_scalar_cells")}
    return {
        "all_passed": True,
        "config": report["scenario"],
        "unit_response_max_residual":
            checks["unit_response"]["detail"]["max_abs_aHw_minus_1"],
        "calibration_loss_mean":
            checks["closed_form_optimality"]["detail"]["calibration_loss_mean"],
        "reconstruction": {
            "learned_mse": recon_detail["learned_mse"],
            "delay_sum_mse": recon_detail["delay_sum_mse"],
            "improvement_factor_vs_delay_sum":
                recon_detail["improvement_factor_vs_delay_sum"]},
        "gradient_fd_max_abs_error": {
            "mixed": fd_detail["grad_mixed_fd_max_abs_error"],
            "calibration": fd_detail["grad_calibration_fd_max_abs_error"]},
        "partitions": partition_summary,
        "communication_scaling": report["communication_scaling"],
        "framing_dft_peak_bin": checks["framing_dft_peak"]["detail"]["peak_bin"],
        "time_domain_mse": checks["time_domain_end_to_end"]["detail"]["reconstruction_mse"],
    }


WORKFLOWS = {work.__name__: work for work in (slice_view, opposing_write, broadcast_output,
    transposed_reshape, sliding, indexed_accumulation, reduction, batched_linear,
    pad_join, diagonal_write, beam_distributed)}

if __name__ == '__main__':
    selection = sys.argv[1:]
    selected = WORKFLOWS if not selection else {name: WORKFLOWS[name] for name in selection}
    print(json.dumps({name: run() for name, run in selected.items()}, allow_nan=False))
