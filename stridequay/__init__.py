"""CPU reference tensor views and layout-aware operators."""
from .coherence import (
    WEIGHT_PER_RECORD_MSE,
    WEIGHT_RECORD_EQUAL,
    WEIGHT_WINDOW_EQUAL,
    BatchResult,
    CoherenceConfig,
    Fragment,
    FragmentSource,
    ReadAuditor,
    RecordSpec,
    TargetPoint,
    assert_invariance,
    compare_gradient_maps,
    config_from_bins,
    diagnose_against_reference,
    grid_frequencies,
    resolve_target_bin,
    run_coherence_batch,
    run_sharded_batch,
    run_whole_reference,
    WholeRecordSource,
)
from .aliasing import overlap
from .assignment import assign
from .axis_views import slabs
from .broadcast import broadcast
from .concatenate import concatenate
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
