"""Small dense linear algebra used by leave-one-out Procrustes training.

Everything here is plain Python floats and the standard library, matching the
reference-runtime style of the surrounding package. Matrices are lists of
rows, each row a list of floats.
"""
from math import copysign, fsum, sqrt


def zeros(rows, cols=None):
    cols = rows if cols is None else cols
    return [[0.0 for _ in range(cols)] for _ in range(rows)]


def identity(dim):
    matrix = zeros(dim)
    for i in range(dim):
        matrix[i][i] = 1.0
    return matrix


def transpose(matrix):
    rows = len(matrix)
    cols = len(matrix[0])
    return [[matrix[row][col] for row in range(rows)] for col in range(cols)]


def matmul(left, right):
    if len(left[0]) != len(right):
        raise ValueError('matmul shape mismatch')
    rows, shared = len(left), len(right)
    cols = len(right[0])
    out = zeros(rows, cols)
    for i in range(rows):
        left_row = left[i]
        out_row = out[i]
        for k in range(shared):
            scale = left_row[k]
            if scale == 0.0:
                continue
            right_row = right[k]
            for j in range(cols):
                out_row[j] += scale * right_row[j]
    return out


def matvec(matrix, vector):
    return [fsum(matrix[i][j] * vector[j] for j in range(len(vector)))
            for i in range(len(matrix))]


def outer(left, right):
    """Outer product left (column) times right (row)."""
    return [[lv * rv for rv in right] for lv in left]


def add_into(target, other, scale=1.0):
    for i, row in enumerate(other):
        target_row = target[i]
        for j, value in enumerate(row):
            target_row[j] += scale * value


def frobenius_squared(matrix):
    return fsum(value * value for row in matrix for value in row)


def gram_schmidt(columns):
    """Orthonormalize the supplied column vectors in order (modified GS)."""
    basis = []
    for column in columns:
        projected = column[:]
        for existing in basis:
            overlap = fsum(existing[k] * projected[k] for k in range(len(column)))
            for k in range(len(column)):
                projected[k] -= overlap * existing[k]
        norm = sqrt(fsum(value * value for value in projected))
        if norm == 0.0:
            raise ValueError('linearly dependent columns cannot be orthonormalized')
        basis.append([value / norm for value in projected])
    return basis


def jacobi_svd(matrix, *, tol=1e-14, max_sweeps=100):
    """One-sided Jacobi singular value decomposition.

    Returns ``(U, sigmas, vt)`` with ``matrix == U diag(sigmas) vt``, ``U`` and
    ``V`` orthogonal (``vt`` is the transpose of ``V``), and singular values
    sorted from largest to smallest. The one-sided scheme only rotates columns,
    so it stays accurate for small dimensions without calling BLAS or LAPACK.
    """
    dim = len(matrix)
    if any(len(row) != dim for row in matrix):
        raise ValueError('jacobi_svd expects a square matrix')
    work = [row[:] for row in matrix]
    v_matrix = identity(dim)
    fro2 = fsum(value * value for row in work for value in row)
    if fro2 == 0.0:
        return identity(dim), [0.0] * dim, identity(dim)
    for _ in range(max_sweeps):
        off_diagonal_energy = 0.0
        for p in range(dim):
            for q in range(p + 1, dim):
                alpha = fsum(work[k][p] * work[k][p] for k in range(dim))
                beta = fsum(work[k][q] * work[k][q] for k in range(dim))
                gamma = fsum(work[k][p] * work[k][q] for k in range(dim))
                off_diagonal_energy += gamma * gamma
                if alpha == 0.0 or beta == 0.0:
                    continue
                if abs(gamma) <= tol * sqrt(alpha * beta):
                    continue
                zeta = (beta - alpha) / (2.0 * gamma)
                tangent = copysign(1.0, zeta) / (abs(zeta) + sqrt(1.0 + zeta * zeta))
                cosine = 1.0 / sqrt(1.0 + tangent * tangent)
                sine = cosine * tangent
                for k in range(dim):
                    wp, wq = work[k][p], work[k][q]
                    work[k][p] = cosine * wp - sine * wq
                    work[k][q] = sine * wp + cosine * wq
                    vp, vq = v_matrix[k][p], v_matrix[k][q]
                    v_matrix[k][p] = cosine * vp - sine * vq
                    v_matrix[k][q] = sine * vp + cosine * vq
        if off_diagonal_energy <= tol * tol * fro2:
            break
    columns = [[work[k][j] for k in range(dim)] for j in range(dim)]
    sigmas = []
    u_columns = []
    for j, column in enumerate(columns):
        norm = sqrt(fsum(value * value for value in column))
        sigmas.append(norm)
        if norm > tol * sqrt(fro2):
            u_columns.append([value / norm for value in column])
        else:
            # Rank-deficient column: fill an arbitrary direction orthogonal to
            # the singular vectors already fixed.
            filler = None
            for candidate in identity(dim):
                trial = candidate[:]
                for existing in u_columns:
                    overlap = fsum(existing[k] * trial[k] for k in range(dim))
                    for k in range(dim):
                        trial[k] -= overlap * existing[k]
                trial_norm = sqrt(fsum(value * value for value in trial))
                if trial_norm > 0.5:
                    filler = [value / trial_norm for value in trial]
                    break
            u_columns.append(filler)
    order = sorted(range(dim), key=sigmas.__getitem__, reverse=True)
    sigmas = [sigmas[j] for j in order]
    u_matrix = transpose([u_columns[j] for j in order])
    v_ordered = [[v_matrix[k][j] for j in order] for k in range(dim)]
    v_matrix = v_ordered
    # An SVD fixes U and V only up to a shared sign flip per singular pair.
    # The one-sided rotations can therefore land on det(U) != det(V); align the
    # frames so that Q = U V^T is a proper orthogonal Procrustes factor and the
    # polar-factor calculus stays self-consistent.
    def determinant(square):
        if len(square) == 1:
            return square[0][0]
        total = 0.0
        for col in range(len(square)):
            minor = [row[:col] + row[col + 1:] for row in square[1:]]
            sign = 1.0 if col % 2 == 0 else -1.0
            total += sign * square[0][col] * determinant(minor)
        return total

    if determinant(u_matrix) * determinant(v_matrix) < 0.0 and sigmas[-1] > 0.0:
        # Flip the same singular pair on both sides: the SVD product
        # U diag(s) V^T is unchanged, while det(U) and det(V) now agree.
        for row in u_matrix:
            row[-1] = -row[-1]
        for row in v_matrix:
            row[-1] = -row[-1]
    return u_matrix, sigmas, transpose(v_matrix)
