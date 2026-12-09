"""Whole-image height reconstruction from tiled directed neighbour differences.

A height model reports a directed difference ``d_e = h[head_e] - h[tail_e]`` for
each valid adjacent pixel pair ``e = (tail, head)``.  Images are measured in
tiles, so every tile owns the raw differences it produced and the annotations it
stores, while the reconstruction itself is posed over the whole image:

* the heights must equal the known reference height at every reference pixel
  (each connected region has at least one), and
* the sum of squared residuals ``(h[head] - h[tail] - d_e) ** 2`` over all
  observed directed edges is minimised, seam edges included.

The training loss is the full-batch mean squared error between the reconstructed
heights and the independent per-pixel height annotations.

Minimising the residual objective over the free pixels subject to the reference
heights gives the normal equations

    B_free^T B_free h_free = B_free^T d - B_free^T B_anchor r

with ``B`` the incidence matrix of the edge set.  Differentiating the implicit
solution gives each raw difference the gradient ``u[head] - u[tail]``, where
``B_free^T B_free u = dLoss/dh_free`` and ``u`` vanishes on reference pixels;
references are fixed, so no gradient flows through them.

The assembled sums are taken in one canonical order derived from the unordered
edge set alone.  Consequently the loss, the reconstructed heights and the
gradient of every raw difference are identical for any tiling of the same image,
so a shard receiving only its local edges and annotations reproduces exactly the
result of a single central solve.
"""
from math import fsum, isfinite

from .coordinates import checked_coordinate
from .creation import tensor
from .shape import checked_shape, size
from .strides import row_major
from .view import Tensor


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_edge(item, rank):
    if not isinstance(item, (tuple, list)) or len(item) != 3:
        return False
    tail, head, difference = item
    return (isinstance(tail, (tuple, list)) and isinstance(head, (tuple, list))
            and len(tail) == rank and len(head) == rank and _is_number(difference))


def _edge_item(item, rank):
    if not _is_edge(item, rank):
        raise ValueError('every edge must be a (tail, head, difference) triple')
    return (item[0], item[1], float(item[2]))


def _split_edges(edges, rank):
    """Flatten edges, keeping the caller's order and any per-tile grouping."""
    edges = [] if edges is None else list(edges)
    if not edges:
        return [], [], False
    if _is_edge(edges[0], rank):
        flat = [_edge_item(item, rank) for item in edges]
        return flat, [(index, index + 1) for index in range(len(flat))], False
    flat, groups = [], []
    for group in edges:
        items = [_edge_item(item, rank) for item in group]
        groups.append((len(flat), len(flat) + len(items)))
        flat.extend(items)
    return flat, groups, True


def _reference_entries(references):
    if references is None:
        return ()
    if hasattr(references, 'items'):
        return tuple(references.items())
    entries = tuple(references)
    for entry in entries:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError('reference heights must be coordinate-height pairs')
    return entries


def _solve_spd(matvec, diagonal, right):
    """Jacobi-preconditioned conjugate gradients for a symmetric positive definite system."""
    count = len(right)
    solution = [0.0] * count
    if count == 0:
        return solution
    residual = [float(value) for value in right]
    scale = fsum(residual[i] * residual[i] / diagonal[i] for i in range(count))
    if scale <= 0.0:
        if scale == 0.0:
            return solution
        raise ValueError('height normal equations are not positive definite')
    z = [residual[i] / diagonal[i] for i in range(count)]
    direction = list(z)
    rz = scale
    for _ in range(max(64, 4 * count + 10)):
        curved = matvec(direction)
        curvature = fsum(direction[i] * curved[i] for i in range(count))
        if curvature <= 0.0:
            raise ValueError('height normal equations are not positive definite')
        step = rz / curvature
        for i in range(count):
            solution[i] += step * direction[i]
            residual[i] -= step * curved[i]
        z = [residual[i] / diagonal[i] for i in range(count)]
        next_rz = fsum(residual[i] * z[i] for i in range(count))
        if next_rz <= 1e-30 * scale:
            break
        beta = next_rz / rz
        direction = [z[i] + beta * direction[i] for i in range(count)]
        rz = next_rz
    return solution


class _Problem:
    """Canonical, tiling-independent form of one whole-image reconstruction."""

    def __init__(self, shape, edges, references):
        self.shape = checked_shape(shape)
        rank = len(self.shape)
        self.strides = row_major(self.shape)
        self.count = size(self.shape)
        if not self.count:
            raise ValueError('height reconstruction requires at least one pixel')

        self.flat, self.groups, self.grouped = _split_edges(edges, rank)

        anchors = {}
        for coordinate, value in _reference_entries(references):
            if not _is_number(value) or not isfinite(float(value)):
                raise ValueError('reference heights must be finite numbers')
            index = self._index(coordinate)
            if index in anchors and anchors[index] != float(value):
                raise ValueError('conflicting reference heights for one pixel')
            anchors[index] = float(value)
        self.anchors = anchors

        keyed = [(self._index(tail), self._index(head), difference)
                 for tail, head, difference in self.flat]
        if any(not isfinite(difference) for _, _, difference in keyed):
            raise ValueError('height differences must be finite')
        # Canonical sorted order makes every assembled sum independent of the
        # order and grouping in which tiles supplied their edges.
        self.records = canonical = sorted(keyed)
        position_of = {record: position for position, record in enumerate(canonical)}
        self.order = [position_of[record] for record in keyed]

        degree = [0] * self.count
        adjacency = [[] for _ in range(self.count)]
        for tail, head, _ in canonical:
            degree[tail] += 1
            degree[head] += 1
            adjacency[tail].append(head)
            adjacency[head].append(tail)

        seen = set(anchors)
        for start in range(self.count):
            if start in seen:
                continue
            reached, stack = {start}, [start]
            while stack:
                node = stack.pop()
                for other in adjacency[node]:
                    if other not in reached:
                        reached.add(other)
                        stack.append(other)
            if not reached & seen:
                raise ValueError('a connected component has no reference height')
            seen |= reached

        self.free = [index for index in range(self.count) if index not in anchors]
        self.positions = {index: position for position, index in enumerate(self.free)}
        self.diagonal = [degree[index] for index in self.free]
        self.plans = [(self.positions.get(tail, -1), self.positions.get(head, -1), difference)
                      for tail, head, difference in canonical]
        self.anchor_values = [anchors.get(index, 0.0) for index in range(self.count)]

        right = [0.0] * self.count
        applied = [0.0] * self.count
        for tail, head, difference in canonical:
            right[tail] -= difference
            right[head] += difference
            applied[tail] += self.anchor_values[tail] - self.anchor_values[head]
            applied[head] += self.anchor_values[head] - self.anchor_values[tail]
        self.right = [right[index] - applied[index] for index in self.free]

    def _index(self, coordinate):
        indices = checked_coordinate(coordinate, self.shape)
        return sum(i * step for i, step in zip(indices, self.strides))

    def _matvec(self, vector):
        result = [0.0] * len(self.free)
        for first, second, _ in self.plans:
            left = vector[first] if first >= 0 else 0.0
            right = vector[second] if second >= 0 else 0.0
            if first >= 0:
                result[first] += left - right
            if second >= 0:
                result[second] += right - left
        return result

    def heights(self):
        solved = _solve_spd(self._matvec, self.diagonal, self.right)
        values = list(self.anchor_values)
        for position, index in enumerate(self.free):
            values[index] = solved[position]
        return values

    def loss(self, values, annotations):
        return fsum((values[i] - annotations[i]) ** 2 for i in range(self.count)) / self.count

    def residuals(self, values):
        canonical = [values[head] - values[tail] - difference
                     for tail, head, difference in self.records]
        return [canonical[position] for position in self.order]

    def gradients(self, values, annotations):
        objective = [2.0 * (values[index] - annotations[index]) / self.count
                     for index in self.free]
        multipliers = _solve_spd(self._matvec, self.diagonal, objective)
        dual = [0.0] * self.count
        for position, index in enumerate(self.free):
            dual[index] = multipliers[position]
        canonical = [dual[head] - dual[tail] for tail, head, _ in self.records]
        return [canonical[position] for position in self.order]

    def regroup(self, sequence):
        if not self.grouped:
            return tuple(sequence)
        return tuple(tuple(sequence[start:stop]) for start, stop in self.groups)


def reconstruct_heights(shape, edges, references):
    """Return the reconstructed whole-image height tensor.

    ``edges`` is a flat sequence of ``(tail, head, difference)`` triples or a
    sequence of per-tile groups; ``references`` is a mapping or a sequence of
    ``(coordinate, height)`` pairs.
    """
    return tensor(checked_shape(shape), _Problem(shape, edges, references).heights())


def height_mse(heights, annotations):
    """Full-batch mean squared error between heights and per-pixel annotations.

    ``heights`` is a tensor or a flat row-major sequence; ``annotations`` is a
    tensor or a flat sequence in the same row-major order.
    """
    heights = heights.values() if isinstance(heights, Tensor) else tuple(heights)
    annotations = annotations.values() if isinstance(annotations, Tensor) else tuple(annotations)
    if not heights or len(heights) != len(annotations):
        raise ValueError('mean squared error requires one annotation per pixel')
    return fsum((left - right) ** 2 for left, right in zip(heights, annotations)) / len(heights)


def _number(value):
    if isinstance(value, Tensor):
        raise ValueError('annotations must be scalars or coordinate pairs')
    if not _is_number(value) or not isfinite(float(value)):
        raise ValueError('annotations must be finite numbers')
    return float(value)


def _annotation_values(annotations, problem):
    """Return the per-pixel annotation vector in canonical row-major order.

    ``annotations`` may be a tensor of the image shape, a flat sequence in
    row-major order, or a sequence of ``(coordinate, value)`` pairs.  The
    coordinate form pins each entry to a pixel, so any tiling that keeps the
    annotations it owns reproduces the same full-batch loss.
    """
    rank = len(problem.shape)
    if isinstance(annotations, Tensor):
        if annotations.shape != problem.shape:
            raise ValueError('annotations must cover every pixel')
        return annotations.values()
    if hasattr(annotations, 'items'):
        annotations = list(annotations.items())
    else:
        annotations = list(annotations)
    paired = all(isinstance(item, (tuple, list)) and len(item) == 2
                 and isinstance(item[0], (tuple, list)) and len(item[0]) == rank
                 for item in annotations)
    if not paired:
        values = tuple(_number(value) for value in annotations)
        if len(values) != problem.count:
            raise ValueError('annotations must cover every pixel')
        return values
    values = [None] * problem.count
    for coordinate, value in annotations:
        index = problem._index(coordinate)
        if values[index] is not None:
            raise ValueError('each pixel may carry only one annotation')
        values[index] = _number(value)
    if any(value is None for value in values):
        raise ValueError('annotations must cover every pixel')
    return tuple(values)


def height_training(shape, edges, references, annotations):
    """Reconstruct heights and return the whole-image loss and edge gradients.

    ``annotations`` is a tensor of the image shape, a flat sequence in
    row-major order, or a sequence of ``(coordinate, value)`` pairs; together
    the annotations cover every pixel.

    The returned mapping holds the reconstructed ``heights`` tensor, the
    full-batch ``loss``, the raw ``edges`` in caller order, the ``residuals`` of
    those differences, the ``gradients`` of the loss with respect to each raw
    difference (grouped like the input edges when they were grouped), and the
    number of ``free`` pixels solved for.  The canonical assembly depends only
    on the edge set, so the loss and every per-edge gradient are identical for
    any tiling of the same image.
    """
    shape = checked_shape(shape)
    problem = _Problem(shape, edges, references)
    annotations = _annotation_values(annotations, problem)

    values = problem.heights()
    return {'heights': tensor(shape, values),
            'loss': problem.loss(values, annotations),
            'edges': tuple(problem.flat),
            'residuals': problem.regroup(problem.residuals(values)),
            'gradients': problem.regroup(problem.gradients(values, annotations)),
            'free': len(problem.free)}
