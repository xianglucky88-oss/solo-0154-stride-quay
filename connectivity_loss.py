"""Root-level convenience entry for the bottleneck connectivity loss.

The canonical implementation lives in :mod:`stridequay.connectivity` and is
exported from :mod:`stridequay`.  This module only re-exports the public API
so that ``from connectivity_loss import connectivity_loss`` works when the
workspace root is on ``sys.path``.
"""

from stridequay.connectivity import (  # noqa: F401
    ConnectivityLoss,
    Edge,
    Gradient,
    Grid,
    LossResult,
    PairConnection,
    bottleneck_connections,
    bottleneck_connectivity_loss,
    bottleneck_loss,
    build_edges,
    compute_bottleneck_connections,
    compute_connectivity_loss,
    connectedness_loss,
    connectivity_loss,
    connectivity_loss_and_grad,
    connectivity_mse_loss,
    connectivity_scores,
    connectivity_grid,
    route_gradients,
    tiled_connectivity_loss,
    widest_path_connections,
    widest_path_loss,
)

__all__ = [
    'ConnectivityLoss', 'Edge', 'Gradient', 'Grid', 'LossResult',
    'PairConnection', 'bottleneck_connections',
    'bottleneck_connectivity_loss', 'bottleneck_loss', 'build_edges',
    'compute_bottleneck_connections', 'compute_connectivity_loss',
    'connectedness_loss', 'connectivity_loss',
    'connectivity_loss_and_grad', 'connectivity_mse_loss',
    'connectivity_scores', 'connectivity_grid', 'route_gradients',
    'tiled_connectivity_loss', 'widest_path_connections', 'widest_path_loss',
]
