"""Bidirectional round-trip (cycle) consistency over tiled displacement fields.

Given a forward field ``F`` and a backward field ``B`` over the same H x W
image, every integer start point makes a round trip::

    forward start p :  p' = p + F(p)        p'' = p' + B(p')
    backward start q : q' = q + B(q)        q'' = q' + F(q')

The reference displacement at a continuous point is the bilinear value of the
whole reassembled field; corners leaving the whole image read zero. The loss is
the squared distance between the round-trip position and the start, averaged
with equal weight over all forward and backward starts (``2 * H * W`` terms)::

    L = sum(||p'' - p||^2) / (2 * H * W)

Tiles are reassembled before any sampling, so the partitioning is invisible to
the value. Backward gradients are derived analytically and scattered through
the tile address map, reproducing each original field position's whole-image
gradient regardless of how the field was tiled.
"""
from math import floor, fsum

from .interpolation import BilinearEngine, grid_points
from .tiling import Tile, assemble_tiles, scatter_gradient


def _as_tiles(tiles):
    return [tile if isinstance(tile, Tile) else Tile(*tile) for tile in tiles]


def _validate_image_shape(image_shape):
    if len(image_shape) != 2 or any(type(n) is not int or n < 1 for n in image_shape):
        raise ValueError('image_shape must be (height, width), both positive integers')
    return image_shape


def cycle_loss(forward_tiles, backward_tiles, image_shape):
    """Compute the round-trip loss and per-tile gradients.

    Parameters
    ----------
    forward_tiles, backward_tiles:
        Sequences of :class:`~stridequay.tiling.Tile` (or
        ``(view, row, column)`` tuples) whose views have shape
        ``(tile_h, tile_w, 2)``, channel 0 the row displacement and channel 1
        the column displacement.
    image_shape:
        ``(height, width)`` shared by both whole-image fields.

    Returns
    -------
    dict
        ``loss`` (float), ``forward`` and ``backward`` dicts mapping each input
        tile view to a gradient tensor with the view's shape and logical order.
    """
    height, width = _validate_image_shape(image_shape)
    forward_tiles = _as_tiles(forward_tiles)
    backward_tiles = _as_tiles(backward_tiles)
    forward_views = [tile.view for tile in forward_tiles]
    backward_views = [tile.view for tile in backward_tiles]

    forward = assemble_tiles(forward_tiles, (height, width, 2))
    backward = assemble_tiles(backward_tiles, (height, width, 2))
    engine_f = BilinearEngine(forward.field, height, width, 2)
    engine_b = BilinearEngine(backward.field, height, width, 2)

    points = grid_points(height, width)
    scale = 1.0 / (2.0 * height * width)
    terms = []

    # --- Forward starts: p -> p + F(p) -> + B(p') -----------------------
    for y, x in points:
        displacement_f = engine_f.field[
            ((y * width + x) * 2):((y * width + x) * 2 + 2)]
        mid_y = y + displacement_f[0]
        mid_x = x + displacement_f[1]
        sampled_b = engine_b.sample(mid_y, mid_x)
        end_y = mid_y + sampled_b[0]
        end_x = mid_x + sampled_b[1]
        residual_y = end_y - y
        residual_x = end_x - x
        terms.append(residual_y * residual_y + residual_x * residual_x)

        # d L / d end = 2 * residual * scale; end = mid + B(mid).
        grad_end_y = 2.0 * residual_y * scale
        grad_end_x = 2.0 * residual_x * scale
        # Gradient reaching B through the bilinear reference at mid.
        engine_b.backward(mid_y, mid_x, (grad_end_y, grad_end_x))
        # mid = p + F(p), so the same end gradient also reaches F directly.
        cell = (y * width + x) * 2
        engine_f.gradient[cell] += grad_end_y
        engine_f.gradient[cell + 1] += grad_end_x
        # B(mid) depends on mid, whose gradient routes back into F(p).
        grad_mid_y, grad_mid_x = _chain_coordinate_gradient(
            engine_b, mid_y, mid_x, (grad_end_y, grad_end_x))
        engine_f.gradient[cell] += grad_mid_y
        engine_f.gradient[cell + 1] += grad_mid_x

    # --- Backward starts: q -> q + B(q) -> + F(q') ----------------------
    for y, x in points:
        displacement_b = engine_b.field[
            ((y * width + x) * 2):((y * width + x) * 2 + 2)]
        mid_y = y + displacement_b[0]
        mid_x = x + displacement_b[1]
        sampled_f = engine_f.sample(mid_y, mid_x)
        end_y = mid_y + sampled_f[0]
        end_x = mid_x + sampled_f[1]
        residual_y = end_y - y
        residual_x = end_x - x
        terms.append(residual_y * residual_y + residual_x * residual_x)

        grad_end_y = 2.0 * residual_y * scale
        grad_end_x = 2.0 * residual_x * scale
        engine_f.backward(mid_y, mid_x, (grad_end_y, grad_end_x))
        cell = (y * width + x) * 2
        engine_b.gradient[cell] += grad_end_y
        engine_b.gradient[cell + 1] += grad_end_x
        grad_mid_y, grad_mid_x = _chain_coordinate_gradient(
            engine_f, mid_y, mid_x, (grad_end_y, grad_end_x))
        engine_b.gradient[cell] += grad_mid_y
        engine_b.gradient[cell + 1] += grad_mid_x

    loss = fsum(terms) * scale
    forward_grads = scatter_gradient(forward, engine_f.gradient, forward_views)
    backward_grads = scatter_gradient(backward, engine_b.gradient, backward_views)
    return {'loss': loss, 'forward': forward_grads, 'backward': backward_grads}


def _chain_coordinate_gradient(engine, y, x, grad_output):
    """Gradient of a scalar w.r.t. the sampled point's coordinates.

    A bilinear value vector ``v = sum_k w_k(y, x) * v_k`` has Jacobian
    ``dv_c / d coord_j = sum_k (partial w_k / partial coord_j) * v_kc``. The
    returned coordinate gradient is ``sum_c grad_output_c * dv_c / d coord_j``.
    Out-of-range corners have zero weight and zero derivative everywhere.
    """
    base_y, base_x = floor(y), floor(x)
    wy, wx = y - base_y, x - base_x
    # (corner y, corner x, d weight / d y, d weight / d x)
    corners = ((base_y, base_x, -(1.0 - wx), -(1.0 - wy)),
               (base_y, base_x + 1, -wx, 1.0 - wy),
               (base_y + 1, base_x, 1.0 - wx, -wy),
               (base_y + 1, base_x + 1, wx, wy))
    grad_y = 0.0
    grad_x = 0.0
    for corner_y, corner_x, d_weight_y, d_weight_x in corners:
        if 0 <= corner_y < engine.height and 0 <= corner_x < engine.width:
            start = (corner_y * engine.width + corner_x) * engine.channels
            dot_y = 0.0
            dot_x = 0.0
            for channel, grad in enumerate(grad_output):
                value = engine.field[start + channel]
                dot_y += grad * d_weight_y * value
                dot_x += grad * d_weight_x * value
            grad_y += dot_y
            grad_x += dot_x
    return grad_y, grad_x
