"""Dictionary-learning alias module; see :mod:`stridequay.sparse`."""
from .sparse import *  # noqa: F401,F403
from .sparse import (DistributedSparseResult, End, FeatureEnd, SparseDictionaryResult,
                     SparseEnd, TrainingResult, build_feature_ends,
                     dictionary_gradient, dictionary_gradient_step,
                     distributed_sparse, elastic_net_codes, elastic_net_coefficients,
                     fit_sparse_dictionary, heldout_loss, sparse_codes,
                     sparse_dictionary, train_sparse_dictionary)
