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
from .sparse import (Client, Device, DistributedSparseResult, End, Endpoint, FeatureEnd,
                     Node, Party, Shard, SparseDictionary, SparseDictionaryModel,
                     SparseDictionaryResult, SparseEnd, TrainingResult, Worker,
                     as_matrix, build_feature_ends, compute_sparse_codes, dict_gradient,
                     dictionary_gradient, dictionary_gradient_step, dictionary_gradients,
                     distributed_evaluation, distributed_sparse,
                     distributed_sparse_dictionary, elastic_net, elastic_net_codes,
                     elastic_net_coefficients, encode_samples, evaluate_ends,
                     evaluate_sparse_dictionary, fit_sparse_dictionary, heldout_loss,
                     heldout_residuals, held_out_loss, held_out_mse, holdout_loss,
                     mean_squared_reconstruction_error, reconstruction_mse, solve_elastic_net,
                     solve_sparse_codes, sparse_codes, sparse_dictionary,
                     sparse_dictionary_ends, sparse_encode, train_sparse_dictionary)
from .storage import Storage
from .view import Tensor
from .windows import windows
