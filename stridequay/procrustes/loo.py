"""Leave-one-out orthogonal Procrustes training over sharded data.

Two encoders produce paired row vectors ``X`` and ``Y``. For every sample the
held-out alignment error is the squared distance after an orthogonal alignment
whose Procrustes transform is fitted on all the *other* samples. The module
returns the mean held-out error and its gradients with respect to the original
vectors of both sides.

Communication design
--------------------
Only summaries ever cross worker boundaries, so for fixed dimension ``d`` and
worker count the number of exchanged numeric terms is independent of the
sample count:

1. one sum-all-reduce of the ``d x d`` cross-covariance ``K = sum x y^T`` plus
   two scalar squared-norm sums;
2. after every worker has fitted its own leave-one-out transforms locally, one
   sum-all-reduce of the ``d x d`` loss sensitivity ``G_K = sum_i d e_i / d K_i``
   plus the scalar error sum and a uniqueness flag.

Raw vectors never leave their owning worker, and because every reduced quantity
is a plain sum the sharded result equals the centralized one and is invariant to
sample permutation.
"""
from math import fsum

from .comm import Communicator, NonUniqueAlignment
from .linear import add_into, jacobi_svd, matmul, matvec, outer, transpose, zeros


def _as_rows(values):
    """Accept plain lists of rows or stridequay tensors (n, d)."""
    if hasattr(values, 'values') and hasattr(values, 'shape'):
        flat = list(values.values())
        n, d = values.shape
        return [flat[row * d:(row + 1) * d] for row in range(n)]
    rows = [list(row) for row in values]
    if rows and any(len(row) != len(rows[0]) for row in rows):
        raise ValueError('all vectors must share one dimension')
    return rows


def _svd_cross_covariance(k_minus, tol):
    """SVD of a leave-one-out cross-covariance plus the rank test."""
    u_matrix, sigmas, vt = jacobi_svd(k_minus)
    scale = sigmas[0] if sigmas else 0.0
    if scale == 0.0 or sigmas[-1] <= tol * scale:
        return None
    return u_matrix, sigmas, vt


def _fit_sensitivity(u_matrix, sigmas, vt, held_x, held_y, minus_count):
    """Gradient ``G_i = d e_i / d K_i`` of the held-out error.

    With ``M_i = K_i / (n-1) = U diag(s) V^T`` and ``Q = U V^T`` the polar
    factor tangent is ``dQ = U Omega_tilde V^T``. Differentiating the SVD and
    writing ``C_tilde = U^T dM V`` gives, off the diagonal,

        Omega_tilde_pq = (C_pq - C_qp) / (s_p + s_q).

    Since ``d e_i = -2 x_i^T dQ y_i`` and only the skew part of ``C_tilde``
    feeds ``Omega_tilde``, the adjoint collapses to
    ``G_i = -2/(n-1) U Omega_tilde V^T`` with
    ``Omega_tilde_pq = (a_p b_q - a_q b_p)/(s_p+s_q)`` where
    ``a = U^T x_i`` and ``b = V^T y_i``. Full rank makes every denominator
    positive, so the derivative exists even when singular values repeat.
    """
    dim = len(sigmas)
    a_vec = matvec(transpose(u_matrix), held_x)
    b_vec = matvec(vt, held_y)
    omega = zeros(dim)
    for p in range(dim):
        for q in range(p + 1, dim):
            entry = ((a_vec[p] * b_vec[q] - a_vec[q] * b_vec[p])
                     / (sigmas[p] + sigmas[q]))
            omega[p][q] = entry
            omega[q][p] = -entry
    sensitivity = matmul(matmul(u_matrix, omega), vt)
    scale = -2.0 / minus_count
    for row in sensitivity:
        for j in range(dim):
            row[j] *= scale
    return sensitivity


def _train_shard(rank, shard_x, shard_y, sample_count, dim, comm, tol):
    """Run the full collective protocol for one worker."""
    local_k = zeros(dim)
    local_xx = 0.0
    local_yy = 0.0
    for x_row, y_row in zip(shard_x, shard_y):
        add_into(local_k, outer(x_row, y_row))
        local_xx += fsum(value * value for value in x_row)
        local_yy += fsum(value * value for value in y_row)

    global_k = comm.all_reduce(rank, local_k)
    global_xx = comm.all_reduce(rank, local_xx)
    global_yy = comm.all_reduce(rank, local_yy)

    minus_count = sample_count - 1
    # Local accumulator for sum_i x_i^T Q_{-i} y_i. Combined with the global
    # norm sums this rebuilds every per-pair held-out error without shipping
    # any per-sample quantity, so the collective payload stays n-independent.
    local_quadratic = 0.0
    local_sensitivity = zeros(dim)
    local_degenerate = 0
    fits = []
    for x_row, y_row in zip(shard_x, shard_y):
        k_minus = [row[:] for row in global_k]
        add_into(k_minus, outer(x_row, y_row), -1.0)
        # SVD of K_minus and of K_minus/(n-1) share U and V; singular values
        # only differ by the positive factor 1/(n-1), so rank is tested here.
        decomposition = _svd_cross_covariance(k_minus, tol)
        if decomposition is None:
            local_degenerate = 1
            continue
        u_matrix, sigmas, vt = decomposition
        # jacobi_svd hands back V^T directly, so Q = U V^T = U vt.
        q_matrix = matmul(u_matrix, vt)
        aligned = matvec(q_matrix, y_row)
        local_quadratic += fsum(xv * qv for xv, qv in zip(x_row, aligned))
        sensitivity = _fit_sensitivity(u_matrix,
                                       [sigma / minus_count for sigma in sigmas],
                                       vt, x_row, y_row, minus_count)
        add_into(local_sensitivity, sensitivity)
        fits.append((x_row, y_row, q_matrix, sensitivity))

    flag_sum = comm.all_reduce(rank, local_degenerate)
    global_sensitivity = comm.all_reduce(rank, local_sensitivity)
    global_quadratic = comm.all_reduce(rank, local_quadratic)
    if flag_sum:
        raise NonUniqueAlignment(
            'a leave-one-out Procrustes fit is not unique; batch cannot train')

    # sum_i e_i = sum_i (x_i^T x_i + y_i^T y_i) - 2 sum_i x_i^T Q_{-i} y_i
    total_error = global_xx + global_yy - 2.0 * global_quadratic
    grad_x, grad_y = [], []
    inv_n = 1.0 / sample_count
    for x_row, y_row, q_matrix, sensitivity in fits:
        aligned = matvec(q_matrix, y_row)
        qt_x = matvec(transpose(q_matrix), x_row)
        # The held-out pair contributes its own norm directly; every other fit
        # reaches this sample only through the global cross-covariance channel.
        gx_matrix = [global_sensitivity[r][:] for r in range(dim)]
        add_into(gx_matrix, sensitivity, -1.0)
        gy_matrix = transpose(gx_matrix)
        gx = [inv_n * (matvec(gx_matrix, y_row)[r]
                       + 2.0 * (x_row[r] - aligned[r])) for r in range(dim)]
        gy = [inv_n * (matvec(gy_matrix, x_row)[r]
                       + 2.0 * (y_row[r] - qt_x[r])) for r in range(dim)]
        grad_x.append(gx)
        grad_y.append(gy)
    return total_error * inv_n, grad_x, grad_y


def train_mesh(shards_x, shards_y, *, comm=None, tol=1e-12):
    """Train on ``world_size`` shards.

    ``shards_x[k]`` and ``shards_y[k]`` are the paired rows owned by worker
    ``k``. Returns ``(mean_error, shard_grad_x, shard_grad_y, comm)`` where the
    gradient lists follow the shard/row ordering of the inputs. Raises
    :class:`NonUniqueAlignment` if any leave-one-out transform is non-unique.
    """
    shards_x = [_as_rows(shard) for shard in shards_x]
    shards_y = [_as_rows(shard) for shard in shards_y]
    if len(shards_x) != len(shards_y):
        raise ValueError('both encoders need one shard per worker')
    world_size = len(shards_x)
    counts = [len(shard) for shard in shards_x]
    if any(len(sx) != len(sy) for sx, sy in zip(shards_x, shards_y)):
        raise ValueError('paired shards must have equal row counts')
    sample_count = sum(counts)
    if sample_count < 2:
        raise ValueError('leave-one-out needs at least two samples')
    first_row = next(row for shard in shards_x for row in shard)
    dim = len(first_row)
    if dim < 2:
        raise ValueError(
            'dimension one is unsupported: O(1) = {+1, -1} makes the Procrustes '
            'optimum a discontinuous sign choice with no usable gradient')
    if any(len(row) != dim for shard in shards_x for row in shard) or \
       any(len(row) != dim for shard in shards_y for row in shard):
        raise ValueError('all vectors must share one dimension')
    if sample_count <= dim:
        raise NonUniqueAlignment(
            'fewer samples than dimensions cannot determine every '
            'leave-one-out orthogonal transform')

    import threading

    communicator = comm or Communicator(world_size)
    if communicator.world_size != world_size:
        raise ValueError('communicator world size does not match shard count')
    results = [None] * world_size
    errors = []

    def worker(rank):
        try:
            results[rank] = _train_shard(rank, shards_x[rank], shards_y[rank],
                                         sample_count, dim, communicator, tol)
        except NonUniqueAlignment as failure:
            errors.append(failure)

    threads = [threading.Thread(target=worker, args=(rank,))
               for rank in range(world_size)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    mean_error = results[0][0]
    return (mean_error,
            [result[1] for result in results],
            [result[2] for result in results],
            communicator)


def train_centralized(rows_x, rows_y, *, tol=1e-12):
    """Convenience wrapper: the same protocol on a single worker."""
    mean_error, grad_x, grad_y, _ = train_mesh([rows_x], [rows_y], tol=tol)
    return mean_error, grad_x[0], grad_y[0]
