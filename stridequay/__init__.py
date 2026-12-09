"""CPU reference tensor views and layout-aware operators."""
from .aliasing import overlap
from .assignment import assign
from .axis_views import slabs
from .broadcast import broadcast
from .concatenate import concatenate
from .creation import tensor
from .cycle import cycle_loss
from .diagnostics import describe
from .diagonal import diagonal
from .elementwise import map_binary
from .gather import gather
from .interpolation import bilinear_sample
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
from .tiling import Tile, assemble_tiles, scatter_gradient
from .view import Tensor
from .windows import windows
