"""Whole-image reference implementation, test side only.

This module deliberately lives outside the :mod:`mal` package: the training
code never materialises a full-image feature tensor, while the acceptance
harness is allowed to build one to act as the ground-truth baseline.  It
re-derives every edge score and every feature gradient independently of the
tiled code paths.
"""
from mal.geometry import all_edge_keys, edge_endpoints
from mal.maximin import kruskal_maximin


def full_image_features(grid):
    """Materialise an (H, W, C) feature tensor -- reference harness only."""
    h, w, c = grid.height, grid.width, grid.channels
    tensor = [[[0.0] * c for _ in range(w)] for _ in range(h)]
    for row in range(h):
        for col in range(w):
            block = grid.owner(row, col)
            for channel in range(c):
                tensor[row][col][channel] = block.feature_at(row, col, channel)
    return tensor


def reference_loss(features_by_image, pair_batches):
    """Independent baseline: scores, MSE and per-pixel feature gradients.

    Returns ``(loss, pair_results, gradients)`` where ``pair_results`` lists
    ``(connectivity, edge_key_or_none)`` per pair and ``gradients`` is a list
    (per batch image) of ``{(row, col, channel): grad}`` dictionaries.
    """
    height = len(features_by_image[0])
    width = len(features_by_image[0][0])
    channels = len(features_by_image[0][0][0])

    gradients = [{} for _ in features_by_image]
    pair_results = []
    squared_sum = 0.0
    total_pairs = 0

    for image_index, (features, pairs) in enumerate(
        zip(features_by_image, pair_batches)
    ):
        keys = all_edge_keys(height, width)
        scores = []
        for key in keys:
            (r0, c0), (r1, c1) = edge_endpoints(height, width, key)
            score = 0.0
            for channel in range(channels):
                score += features[r0][c0][channel] * features[r1][c1][channel]
            scores.append(score)

        queries = [
            (r0 * width + c0, r1 * width + c1)
            for (r0, c0), (r1, c1), _label in pairs
        ]
        answers = kruskal_maximin(keys, scores, height, width, queries)

        for qi, (edge_index, connectivity, first_id, second_id) in enumerate(answers):
            label = float(pairs[qi][2])
            squared_sum += (connectivity - label) ** 2
            total_pairs += 1
            if edge_index == -1:
                pair_results.append((connectivity, None))
                continue
            pair_results.append((connectivity, keys[edge_index]))
            coefficient = 2.0 * (connectivity - label)
            (r0, c0), (r1, c1) = edge_endpoints(height, width, keys[edge_index])
            for channel in range(channels):
                g0 = gradients[image_index].get((r0, c0, channel), 0.0)
                g1 = gradients[image_index].get((r1, c1, channel), 0.0)
                gradients[image_index][(r0, c0, channel)] = (
                    g0 + coefficient * features[r1][c1][channel]
                )
                gradients[image_index][(r1, c1, channel)] = (
                    g1 + coefficient * features[r0][c0][channel]
                )

    return squared_sum / total_pairs, pair_results, gradients
