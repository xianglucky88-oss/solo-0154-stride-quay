"""Four-neighbour affinity edges scored directly from feature tiles.

An edge score is the inner product of the endpoint feature vectors, as in
Maximin Affinity Learning (Meng et al., ECCV 2020).  Edges fully inside a
tile use the owning block's storage; edges crossing a seam read the two
endpoint vectors through read-only seam views.  No whole-image feature
tensor is ever constructed.
"""
from dataclasses import dataclass

from .geometry import all_edge_keys, edge_endpoints


@dataclass(frozen=True, slots=True)
class ScoredEdge:
    key: tuple            # canonical coordinate key (row, col, kind)
    endpoints: tuple      # ((r0, c0), (r1, c1)) in original coordinates
    score: float          # inner product of the two endpoint features
    crosses_seam: bool


def _dot_owned(grid, row, col):
    """Inner product contribution reader for one original-image pixel."""
    block = grid.owner(row, col)
    return [block.feature_at(row, col, c) for c in range(grid.channels)]


def score_edges(grid):
    """Score every four-neighbour edge of the whole image from tile storage.

    Returns edges sorted by canonical coordinate key.  The order -- and
    therefore every edge identity -- depends only on original coordinates,
    never on tiling, block submission order or physical tensor views.
    """
    height, width = grid.height, grid.width
    row_cuts, col_cuts = grid.seam_cuts()
    scored = []
    for key in all_edge_keys(height, width):
        (r0, c0), (r1, c1) = edge_endpoints(height, width, key)
        block0, block1 = grid.owner(r0, c0), grid.owner(r1, c1)
        crosses_seam = block0 is not block1
        if crosses_seam:
            # Read-only seam endpoint views; features stay inside their tiles.
            vec0 = block0.seam_view(r0, c0).values()
            vec1 = block1.seam_view(r1, c1).values()
            total = 0.0
            for a, b in zip(vec0, vec1):
                total += a * b
        else:
            total = 0.0
            for channel in range(grid.channels):
                total += block0.feature_at(r0, c0, channel) * block0.feature_at(
                    r1, c1, channel
                )
        scored.append(
            ScoredEdge(
                key=key,
                endpoints=((r0, c0), (r1, c1)),
                score=total,
                crosses_seam=crosses_seam,
            )
        )
    return scored


def edge_index_map(scored_edges):
    """Map canonical edge key -> sorted position, for audit lookups."""
    return {edge.key: index for index, edge in enumerate(scored_edges)}
