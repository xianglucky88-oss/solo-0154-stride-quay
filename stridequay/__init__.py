"""CPU reference tensor views and layout-aware operators."""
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
from .beamforming import (
    ComplexTensor,
    CommLog,
    DistributedResult,
    Endpoint,
    Partition,
    BeamModel,
    SpectrumGradients,
    TrainingResult,
    analyze_array_recording,
    analyze_mono_reference,
    as_complex_tensor,
    assemble_frame_gradients,
    beamform,
    cmat_hermitian,
    cmat_mul,
    cmat_vec,
    cinverse,
    communication_report,
    csolve,
    csum,
    ctensor,
    evaluate_reconstruction,
    finite_difference_gradient_check,
    learn_weights,
    make_scenario,
    partition_endpoints,
    run_distributed,
    spectrum_gradients,
    steering_from_delays,
    train_beamformer,
)
