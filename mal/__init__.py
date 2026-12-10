"""Tiled Maximin Affinity Learning over Stride Quay block tensors."""
from .blocks import (
    BlockSpec,
    FeatureBlock,
    FullImageReconstructionError,
    TiledFeatureGrid,
)
from .edges import ScoredEdge, edge_index_map, score_edges
from .geometry import (
    HORIZONTAL,
    VERTICAL,
    all_edge_keys,
    edge_endpoints,
    edge_key,
    is_seam,
    pixel_coord,
    pixel_id,
)
from .loss import MalOutput, PairRecord, mal_connectivity_loss
from .maximin import connectivity_table, kruskal_maximin

__all__ = [
    "BlockSpec",
    "FeatureBlock",
    "FullImageReconstructionError",
    "TiledFeatureGrid",
    "ScoredEdge",
    "edge_index_map",
    "score_edges",
    "HORIZONTAL",
    "VERTICAL",
    "all_edge_keys",
    "edge_endpoints",
    "edge_key",
    "is_seam",
    "pixel_coord",
    "pixel_id",
    "mal_connectivity_loss",
    "MalOutput",
    "PairRecord",
    "kruskal_maximin",
    "connectivity_table",
]
