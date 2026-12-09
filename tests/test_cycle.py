"""Numerical and tiling-invariance checks for the round-trip cycle loss.

Run from the repository root:

    python3 -I tests/test_cycle.py

These are reference checks, not part of the stridequay package. They verify
that:

* analytic gradients match central finite differences, including at the image
  border where bilinear zero padding applies;
* the loss and every original-position gradient are identical when the same
  fields are presented as one tile, as a non-overlapping grid, and as
  overlapping windows;
* zero padding is governed by the whole image, never by internal tile borders.
"""
import math
import sys

sys.path.insert(0, '/workspace')

from stridequay import Tile, bilinear_sample, cycle_loss, permute, tensor
from stridequay.tiling import assemble_tiles, scatter_gradient


def make_field(height, width, seed):
    values = []
    state = seed
    for _ in range(height * width * 2):
        state = (state * 1103515245 + 12345) % (1 << 31)
        values.append((state / (1 << 30)) - 1.0)
    return tensor((height, width, 2), values)


def whole_image_tiles(field):
    return [Tile(field, 0, 0)]


def grid_tiles(field, block_h, block_w):
    height, width, _ = field.shape
    tiles = []
    for row in range(0, height, block_h):
        for column in range(0, width, block_w):
            view = field_storage_slice(field, row, column,
                                       min(block_h, height - row),
                                       min(block_w, width - column))
            tiles.append(Tile(view, row, column))
    return tiles


def field_storage_slice(field, row, column, tile_h, tile_w):
    # Build an independent contiguous tensor holding the requested region so
    # tiles own their storage, mirroring a real partitioned training pipeline.
    shape = field.shape
    values = []
    for y in range(row, row + tile_h):
        for x in range(column, column + tile_w):
            values.append(field.at(y, x, 0))
            values.append(field.at(y, x, 1))
    return tensor((tile_h, tile_w, 2), values)


def overlapping_tiles(field, window_h, window_w, step):
    height, width, _ = field.shape
    tiles = []
    row = 0
    row_starts = []
    while row + window_h <= height:
        row_starts.append(row)
        if row + window_h == height:
            break
        row = min(row + step, height - window_h)
    if not row_starts or row_starts[-1] != height - window_h:
        row_starts.append(height - window_h)
    for row in dict.fromkeys(row_starts):
        column = 0
        column_starts = []
        while column + window_w <= width:
            column_starts.append(column)
            if column + window_w == width:
                break
            column = min(column + step, width - window_w)
        if not column_starts or column_starts[-1] != width - window_w:
            column_starts.append(width - window_w)
        for column in dict.fromkeys(column_starts):
            tiles.append(Tile(
                field_storage_slice(field, row, column, window_h, window_w),
                row, column))
    return tiles


def gradient_by_view(result, direction):
    # Concatenate per-tile gradients back into a whole-image tensor for
    # elementwise comparison against the single-tile reference.
    return result[direction]


def loss_only(forward_tiles, backward_tiles, shape):
    return cycle_loss(forward_tiles, backward_tiles, shape)['loss']


def finite_difference_check(height, width):
    forward = make_field(height, width, 7)
    backward = make_field(height, width, 19)
    result = cycle_loss([Tile(forward, 0, 0)], [Tile(backward, 0, 0)],
                        (height, width))
    epsilon = 1e-6
    tolerance = 5e-5

    analytic_f = next(iter(result['forward'].values())).values()
    analytic_b = next(iter(result['backward'].values())).values()

    for index in range(height * width * 2):
        numeric = numeric_gradient(forward, backward, (height, width),
                                   'forward', index, epsilon)
        assert math.isclose(numeric, analytic_f[index], rel_tol=tolerance,
                            abs_tol=tolerance), (
            'forward gradient mismatch', index, numeric, analytic_f[index])
        numeric = numeric_gradient(forward, backward, (height, width),
                                   'backward', index, epsilon)
        assert math.isclose(numeric, analytic_b[index], rel_tol=tolerance,
                            abs_tol=tolerance), (
            'backward gradient mismatch', index, numeric, analytic_b[index])
    print(f'finite differences OK on {height}x{width}')


def numeric_gradient(forward, backward, shape, direction, index, epsilon):
    def perturbed(target):
        values = list(target.values())
        values[index] += epsilon
        return tensor(target.shape, values)

    if direction == 'forward':
        plus = perturbed(forward)
        minus_vals = list(forward.values())
        minus_vals[index] -= epsilon
        minus = tensor(forward.shape, minus_vals)
        loss_plus = loss_only([Tile(plus, 0, 0)], [Tile(backward, 0, 0)], shape)
        loss_minus = loss_only([Tile(minus, 0, 0)], [Tile(backward, 0, 0)], shape)
    else:
        plus = perturbed(backward)
        minus_vals = list(backward.values())
        minus_vals[index] -= epsilon
        minus = tensor(backward.shape, minus_vals)
        loss_plus = loss_only([Tile(forward, 0, 0)], [Tile(plus, 0, 0)], shape)
        loss_minus = loss_only([Tile(forward, 0, 0)], [Tile(minus, 0, 0)], shape)
    return (loss_plus - loss_minus) / (2 * epsilon)


def reassemble_gradient(tiles, result, direction, height, width):
    """Stitch per-tile gradient tensors into one (H, W, 2) value tuple."""
    accumulator = [0.0] * (height * width * 2)
    gradients = result[direction]
    for tile in tiles:
        gradient = gradients[tile.view]
        for ty in range(tile.view.shape[0]):
            for tx in range(tile.view.shape[1]):
                for channel in range(2):
                    gy = tile.row + ty
                    gx = tile.column + tx
                    accumulator[(gy * width + gx) * 2 + channel] += gradient.at(
                        ty, tx, channel)
    return tuple(accumulator)


def tiling_invariance_check(height, width):
    forward = make_field(height, width, 3)
    backward = make_field(height, width, 11)
    shape = (height, width)

    reference = cycle_loss(whole_image_tiles(forward), whole_image_tiles(backward),
                           shape)
    ref_f = next(iter(reference['forward'].values())).values()
    ref_b = next(iter(reference['backward'].values())).values()

    partitions = {
        '2x2 grid': (grid_tiles(forward, 2, 2), grid_tiles(backward, 2, 2)),
        '3x2 grid': (grid_tiles(forward, 3, 2), grid_tiles(backward, 3, 2)),
        'overlapping 3x3 step 2': (overlapping_tiles(forward, 3, 3, 2),
                                   overlapping_tiles(backward, 3, 3, 2)),
    }
    for name, (f_tiles, b_tiles) in partitions.items():
        result = cycle_loss(f_tiles, b_tiles, shape)
        assert math.isclose(result['loss'], reference['loss'], rel_tol=1e-12,
                            abs_tol=1e-12), (name, 'loss drift')
        grad_f = reassemble_gradient(f_tiles, result, 'forward', height, width)
        grad_b = reassemble_gradient(b_tiles, result, 'backward', height, width)
        assert grad_f == ref_f, (name, 'forward gradient drift')
        assert grad_b == ref_b, (name, 'backward gradient drift')
        print(f'{name}: loss and per-position gradients identical')


def border_zero_padding_check():
    # With both fields zero everywhere, every in-bounds round trip returns to
    # its start. One start is given a jump that lands fully outside the image;
    # its backward bilinear sample then reads zero at the whole-image border, so
    # the round-trip residual equals the forward jump itself.
    height = width = 4
    forward = tensor((height, width, 2), [0.0] * (height * width * 2))
    backward = tensor((height, width, 2), [0.0] * (height * width * 2))
    f_values = list(forward.values())
    f_values[((2 * width + 1) * 2)] = 100.0
    f_values[((2 * width + 1) * 2) + 1] = -100.0
    forward = tensor(forward.shape, f_values)

    result = cycle_loss([Tile(forward, 0, 0)], [Tile(backward, 0, 0)],
                        (height, width))
    # The jump is seen once from a forward start and once from a backward start
    # (both directions traverse every grid point with equal weight), so the
    # single nonzero displacement contributes two squared-distance terms.
    expected_term = 2.0 * (100.0 ** 2 + (-100.0) ** 2)
    total_terms = 2 * height * width
    assert math.isclose(result['loss'], expected_term / total_terms,
                        rel_tol=1e-12, abs_tol=1e-12), result['loss']

    # The same result must hold when the zero field is split into tiles, which
    # proves the zero padding is driven by the whole image rather than a seam.
    tiled = cycle_loss(grid_tiles(forward, 2, 2), grid_tiles(backward, 2, 2),
                       (height, width))
    assert math.isclose(tiled['loss'], result['loss'], rel_tol=1e-12,
                        abs_tol=1e-12)
    print('whole-image border zero padding OK')


def bilinear_sampler_check():
    field = tensor((2, 2, 1), [1.0, 2.0, 3.0, 4.0])
    sampled = bilinear_sample(field, [(0.5, 0.5)])
    assert math.isclose(sampled.at(0, 0), 2.5), sampled.values()
    # Point halfway out on the top edge: the upper two corners are out of the
    # whole image and read zero; the surviving y=0 row (values 1 and 2) keeps
    # its 0.25 corner weights, so the value is 0.25*1 + 0.25*2 = 0.75.
    edge = bilinear_sample(field, [(-0.5, 0.5)])
    assert math.isclose(edge.at(0, 0), 0.75), edge.values()
    # Fully outside the image: every corner is zero.
    outside = bilinear_sample(field, [(-5.0, -5.0)])
    assert outside.at(0, 0) == 0.0, outside.values()
    print('bilinear sampler and zero padding OK')


def internal_border_check():
    # Sampling exactly on an internal 2x2 tile seam must match the whole-image
    # bilinear value, proving padding is not applied at tile boundaries.
    height = width = 4
    forward = make_field(height, width, 23)
    backward = make_field(height, width, 29)
    whole = assemble_tiles([Tile(backward, 0, 0)], (height, width, 2))
    tiled = assemble_tiles(grid_tiles(backward, 2, 2), (height, width, 2))
    for point in ((1.5, 2.5), (2.0, 1.25), (0.75, 2.0)):
        a = bilinear_sample(tensor((height, width, 2), whole.field), [point])
        b = bilinear_sample(tensor((height, width, 2), tiled.field), [point])
        assert a.values() == b.values(), (point, a.values(), b.values())
    print('internal tile seams do not introduce padding OK')


def noncontiguous_view_check():
    # A transposed view is non-contiguous but still covers the same storage.
    # Assembly must read logical order, and scattered gradients must return in
    # the view's logical order rather than assuming contiguous addresses.
    height = width = 4
    field = tensor((height, width, 2),
                   [float(i) for i in range(height * width * 2)])
    transposed = permute(field, (1, 0, 2))
    assembled = assemble_tiles([Tile(transposed, 0, 0)], (height, width, 2))
    for y in range(height):
        for x in range(width):
            slot = (y * width + x) * 2
            assert assembled.field[slot] == transposed.at(y, x, 0)
            assert assembled.field[slot + 1] == transposed.at(y, x, 1)

    gradient = [1.0] * (height * width * 2)
    gradients = scatter_gradient(assembled, gradient, [transposed])
    result = gradients[transposed]
    assert result.shape == transposed.shape
    assert all(value == 1.0 for value in result.values())

    # End-to-end: presenting a whole field through its spatial transpose as the
    # single tile must still produce finite-difference-correct gradients with
    # respect to that view's logical positions.
    forward = make_field(height, width, 31)
    backward = make_field(height, width, 37)
    ft = permute(forward, (1, 0, 2))
    bt = permute(backward, (1, 0, 2))
    result = cycle_loss([Tile(ft, 0, 0)], [Tile(bt, 0, 0)], (height, width))
    analytic = next(iter(result['forward'].values())).values()
    epsilon = 1e-6
    for index in range(height * width * 2):
        values = list(ft.values())
        values[index] += epsilon
        plus = tensor(ft.shape, values)
        values = list(ft.values())
        values[index] -= epsilon
        minus = tensor(ft.shape, values)
        loss_plus = cycle_loss([Tile(plus, 0, 0)], [Tile(bt, 0, 0)],
                               (height, width))['loss']
        loss_minus = cycle_loss([Tile(minus, 0, 0)], [Tile(bt, 0, 0)],
                                (height, width))['loss']
        numeric = (loss_plus - loss_minus) / (2 * epsilon)
        assert math.isclose(numeric, analytic[index], rel_tol=5e-5,
                            abs_tol=5e-5), (index, numeric, analytic[index])
    print('non-contiguous transposed view assembly and gradients OK')


if __name__ == '__main__':
    bilinear_sampler_check()
    border_zero_padding_check()
    internal_border_check()
    finite_difference_check(4, 4)
    finite_difference_check(5, 3)
    tiling_invariance_check(4, 4)
    tiling_invariance_check(6, 5)
    noncontiguous_view_check()
    print('ALL CYCLE TESTS PASSED')
