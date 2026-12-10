"""Batched maximin-affinity connectivity loss on tiled feature storage.

For every supervised pixel pair in the batch we

1. grow a maximum spanning forest of the whole image's four-neighbour graph
   (edges scored by endpoint inner products), using coordinate-key order to
   break equal-score ties, and record the bottleneck edge of the pair;
2. report that edge's raw score as the pair's connectivity score;
3. apply an MSE loss against the manual label (same region -> 1,
   different region -> 0);
4. push the analytic gradient back through the bottleneck inner product into
   the two endpoint feature blocks, in their original physical layout.

Repeated contributions from the same pixel (several bottleneck edges, or
several supervised pairs sharing one edge) are all accumulated.
"""
from dataclasses import dataclass, field

from .edges import score_edges
from .geometry import edge_endpoints, pixel_id
from .maximin import kruskal_maximin


@dataclass(frozen=True, slots=True)
class PairRecord:
    batch_index: int
    first: tuple             # (row, col), endpoint with smaller original coord
    second: tuple
    label: float
    connectivity: float      # raw bottleneck edge score actually used in loss
    bottleneck_key: tuple    # canonical edge key, or None for identical pixels
    bottleneck_index: int    # sorted edge position, -1 for identical pixels
    crosses_seam: bool


@dataclass(slots=True)
class MalOutput:
    loss: float
    pairs: list = field(default_factory=list)
    per_image: list = field(default_factory=list)  # (n_pairs, image_mse)
    total_pairs: int = 0

    def audit_edges(self):
        """Supervised edges traceable by original-image coordinates."""
        return [
            {
                "batch": record.batch_index,
                "endpoints": [record.first, record.second],
                "label": record.label,
                "connectivity": record.connectivity,
                "edge_key": record.bottleneck_key,
                "crosses_seam": record.crosses_seam,
            }
            for record in self.pairs
        ]


def _normalise_label(label):
    value = float(label)
    if value not in (0.0, 1.0):
        raise ValueError(f"manual label must be 0 or 1, got {label!r}")
    return value


def mal_connectivity_loss(grids, pair_batches, *, accumulate_grad=True):
    """Compute connectivity scores, batch MSE and per-block gradients.

    Parameters
    ----------
    grids:
        One :class:`~mal.blocks.TiledFeatureGrid` per batch element.  Every
        grid must describe the same image geometry and channel count.
    pair_batches:
        Parallel list of supervised pairs.  Each pair is
        ``((row_a, col_a), (row_b, col_b), label)``; labels are 1 for a
        common region and 0 for different regions.
    accumulate_grad:
        When true (training), gradients are added onto each block's gradient
        storage without resetting it first; call ``grid.zero_grad()`` between
        optimizer steps as needed.
    """
    if len(grids) != len(pair_batches):
        raise ValueError("one grid and one pair list are required per batch item")
    if not grids:
        raise ValueError("empty batch")
    height, width, channels = grids[0].height, grids[0].width, grids[0].channels
    for grid in grids[1:]:
        if (grid.height, grid.width, grid.channels) != (height, width, channels):
            raise ValueError("all batch images must share geometry and channels")

    records = []
    per_image = []
    squared_sum = 0.0
    total_pairs = 0

    for batch_index, (grid, pairs) in enumerate(zip(grids, pair_batches)):
        scored = score_edges(grid)
        edge_keys = [edge.key for edge in scored]
        edge_by_index = {index: edge for index, edge in enumerate(scored)}

        queries, labels, raw_pairs = [], [], []
        for (coord_a, coord_b, label) in pairs:
            a = pixel_id(height, width, *coord_a)
            b = pixel_id(height, width, *coord_b)
            queries.append((a, b))
            labels.append(_normalise_label(label))
            raw_pairs.append((coord_a, coord_b))

        # Identical-pixel loss contributes to the loss value but has no edge
        # and therefore no feature gradient.
        image_sq = 0.0
        if queries:
            answers = kruskal_maximin(edge_keys, [e.score for e in scored],
                                      height, width, queries)
            for qi, (edge_index, connectivity, first_id, second_id) in enumerate(answers):
                label = labels[qi]
                image_sq += (connectivity - label) ** 2
                first = divmod(first_id, width)
                second = divmod(second_id, width)
                if edge_index == -1:
                    bottleneck_key, crosses_seam = None, False
                else:
                    edge = edge_by_index[edge_index]
                    bottleneck_key, crosses_seam = edge.key, edge.crosses_seam
                    if accumulate_grad:
                        residual = connectivity - label
                        coefficient = 2.0 * residual
                        (r0, c0), (r1, c1) = edge_endpoints(height, width, bottleneck_key)
                        block0 = grid.owner(r0, c0)
                        block1 = grid.owner(r1, c1)
                        for channel in range(channels):
                            f0 = block0.feature_at(r0, c0, channel)
                            f1 = block1.feature_at(r1, c1, channel)
                            # d/d f0 of sum_c f0_c f1_c -> f1_c, and vice versa.
                            block0.add_feature_grad(r0, c0, channel, coefficient * f1)
                            block1.add_feature_grad(r1, c1, channel, coefficient * f0)
                records.append(
                    PairRecord(
                        batch_index=batch_index,
                        first=first,
                        second=second,
                        label=label,
                        connectivity=connectivity,
                        bottleneck_key=bottleneck_key,
                        bottleneck_index=edge_index,
                        crosses_seam=crosses_seam,
                    )
                )
        n = len(queries)
        per_image.append((n, image_sq / n if n else 0.0))
        squared_sum += image_sq
        total_pairs += n

    if total_pairs == 0:
        raise ValueError("batch contains no supervised pixel pairs")
    return MalOutput(
        loss=squared_sum / total_pairs,
        pairs=records,
        per_image=per_image,
        total_pairs=total_pairs,
    )
