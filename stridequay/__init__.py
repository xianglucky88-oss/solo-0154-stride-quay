"""CPU reference tensor views and layout-aware operators."""
from .aliasing import overlap
from .assignment import assign
from .axis_views import slabs
from .broadcast import broadcast
from .concatenate import concatenate
from .connectivity import (ConnectivityLoss, Edge, Gradient, Grid, LossResult,
                           bottleneck_connections, bottleneck_connectivity_loss,
                           bottleneck_loss, build_edges,
                           compute_bottleneck_connections,
                           compute_connectivity_loss, connectedness_loss,
                           connectivity_loss, connectivity_loss_and_grad,
                           connectivity_mse_loss, connectivity_scores,
                           connectivity_grid, tiled_connectivity_loss,
                           widest_path_connections, widest_path_loss)
from .creation import tensor
from .diagnostics import describe
from .diagonal import diagonal
from .elementwise import map_binary
from .gather import gather
from .layout import Layout
from .linear import linear
from .materialize import materialize
from .matmul import matmul
from .normalization import softmax
from .padding import pad
from .permutation import permute
from .reduction import sum_axis
from .reshape import reshape
from .scatter import scatter_add
from .slicing import select
from .storage import Storage
from .view import Tensor
from .windows import windows
