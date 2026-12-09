"""Whole-image bottleneck connectivity loss for tiled / re-laid-out features.

The segmentation annotation only says whether two pixels belong to the same
region.  Features are image features with a channel axis; the image grid is
the original ``H x W`` pixel grid.  Tiling the features into blocks (or
presenting them through permuted / sliced / reshaped tensor views) must not
change the whole-image result.

Graph and score semantics (the task contract)
---------------------------------------------

* Vertices are the pixels of the original image, addressed by original
  ``(row, column)`` coordinates (row-major order).
* Every horizontally or vertically neighbouring pair is an undirected edge;
  edges crossing tile seams are ordinary edges of the global grid.
* Edge score: ``w(u, v) = dot(f_u, f_v)`` (raw feature inner product).
* Edges have one total strength order: larger score is stronger; for equal
  scores the edge key is the two endpoint ``(row, column)`` coordinates with
  the earlier (row-major) endpoint first, and the edge with the smaller key
  is stronger.  The sort key used by the engine is
  ``(-score, ((r1, c1), (r2, c2)))`` with the endpoints normalized.
* A path's strength is its weakest edge; a pixel pair's connectivity score is
  the bottleneck score of its strongest (widest) path:
  ``conn(a, b) = max_P min_{e in P} w(e)``.
  Kruskal's maximum spanning forest under the total edge order, together with
  its reconstruction tree, yields both the canonical bottleneck value and
  the unique *selected bottleneck edge* for every queried pair (the LCA merge
  edge).  Equal-score ties are resolved by the coordinate key exactly as
  specified.
* The full-batch loss is the mean squared error over every recorded pair
  term across the whole batch: ``L = mean_q (conn_q - y_q)^2`` with
  ``y in {0, 1}`` (same region -> 1, different -> 0).
* Backward routing (explicit, since this runtime has no autograd): for a term
  whose selected bottleneck edge is ``e = (u, v)`` with score ``s = f_u . f_v``
  and upstream gradient ``dL/ds = 2 (s - y) / T`` (``T`` = total term count),
  the gradient is attributed to the original features at the two endpoints:
  ``grad_f[u] += dL/ds * f_v`` and ``grad_f[v] += dL/ds * f_u``.
  Gradients are accumulated in original-image coordinates and can be mapped
  back to every tile / view that owns a pixel, so features stay at their
  owning endpoint.

The implementation uses only the Python standard library and optionally reads
duck-typed array objects (``stridequay.Tensor``, numpy arrays, nested
sequences).  It never calls BLAS or native kernels.
"""

from dataclasses import dataclass

from .creation import tensor as _tensor

__all__ = [
    'Edge',
    'PairConnection',
    'Gradient',
    'Grid',
    'ConnectivityResult',
    'LossResult',
    'ConnectivityLoss',
    'build_edges',
    'bottleneck_connections',
    'connectivity_grid',
    'connectivity_loss',
    'connectivity_scores',
    'connectivity_loss_and_grad',
    'bottleneck_connectivity_loss',
    'tiled_connectivity_loss',
    'compute_connectivity_loss',
]

PAIR_KWARGS = ('pair_indices', 'pair_coordinates', 'pair_coords', 'pair_list',
               'pair_spec', 'coordinates', 'indices', 'pairs')
LABEL_KWARGS = ('pair_labels', 'targets', 'same_region_labels', 'same_region',
                'region_labels', 'label_values', 'y', 'target', 'labels')


# ---------------------------------------------------------------------------
# Structural helpers
# ---------------------------------------------------------------------------

def _is_tensor_like(obj):
    return (hasattr(obj, 'shape') and hasattr(obj, 'at')
            and hasattr(obj, 'values') and hasattr(obj, 'storage'))


def _is_array_like(obj):
    return hasattr(obj, 'shape') and hasattr(obj, '__getitem__') and not isinstance(obj, (str, bytes))


def _at(obj, *indices):
    """Layout-aware read for stridequay Tensors and ordinary arrays."""
    if _is_tensor_like(obj):
        return float(obj.at(*indices))
    return float(obj[indices])


def _shape_of(obj):
    if _is_tensor_like(obj) or _is_array_like(obj):
        try:
            return tuple(int(n) for n in obj.shape)
        except (TypeError, ValueError):
            pass
    shape = []
    current = obj
    while isinstance(current, (list, tuple)):
        shape.append(len(current))
        if len(current) == 0:
            break
        current = current[0]
    return tuple(shape)


def _flatten(obj):
    if _is_tensor_like(obj):
        return tuple(float(v) for v in obj.values())
    out = []

    def walk(value):
        if isinstance(value, (list, tuple)):
            for item in value:
                walk(item)
        else:
            out.append(float(value))

    walk(obj)
    return tuple(out)


def _as_float_tuple(values):
    return tuple(float(v) for v in values)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _nested_depth(obj):
    depth = 0
    current = obj
    while isinstance(current, (list, tuple)):
        depth += 1
        if len(current) == 0:
            return depth
        current = current[0]
    return depth


def _is_number_sequence(obj):
    return (isinstance(obj, (list, tuple)) and len(obj) > 0
            and all(_is_number(x) for x in obj))


# ---------------------------------------------------------------------------
# Core graph objects
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Edge:
    """A grid adjacency edge with its canonical strength ordering key."""

    u: int
    v: int
    ru: int
    cu: int
    rv: int
    cv: int
    score: float
    key: tuple

    @property
    def coord_key(self):
        return self.key

    @property
    def order_key(self):
        """Sort ascending: strongest edge first (score desc, key asc)."""
        return (-self.score, self.key)

    @property
    def endpoints(self):
        return ((self.ru, self.cu), (self.rv, self.cv))


@dataclass(slots=True)
class PairConnection:
    """Result of the widest-path query for one pixel pair."""

    a: int
    b: int
    ra: int
    ca: int
    rb: int
    cb: int
    score: float
    edge: Edge | None
    label: float = 0.0
    term_index: int = -1

    @property
    def pair(self):
        return ((self.ra, self.ca), (self.rb, self.cb))


class Gradient:
    """Dual-access gradient buffer: nested indexing ``g[r][c][k]`` and
    tensor-style ``g.at(r, c, k)`` / ``g.values()`` / ``g.shape``."""

    __slots__ = ('data', 'shape')

    def __init__(self, data):
        self.data = data
        self.shape = _shape_of(data)

    def at(self, *indices):
        node = self.data
        for index in indices:
            node = node[index]
        return float(node)

    def values(self):
        return _flatten(self.data)

    def to_nested(self):
        def freeze(node):
            if isinstance(node, list):
                return tuple(freeze(item) for item in node)
            return float(node)

        return freeze(self.data)

    def to_tensor(self):
        return _tensor(self.shape, self.values())

    def __getitem__(self, index):
        return self.data[index]

    def __iter__(self):
        return iter(self.data)

    def __len__(self):
        return len(self.data)

    def __repr__(self):
        return f'Gradient(shape={self.shape})'


class Grid:
    """One original ``H x W`` image grid with a feature reader and a
    canonical gradient buffer indexed by original coordinates.

    ``reader(r, c, k)`` returns the ``k``-th feature component at original
    pixel coordinate ``(r, c)``.
    """

    __slots__ = ('H', 'W', 'D', 'feature_grid', 'grad', 'name')

    def __init__(self, H, W, D, reader, *, name=''):
        H, W, D = int(H), int(W), int(D)
        if H <= 0 or W <= 0 or D <= 0:
            raise ValueError('grid dimensions must be positive')
        self.H = H
        self.W = W
        self.D = D
        self.name = name
        self.feature_grid = [
            [tuple(float(reader(r, c, k)) for k in range(D)) for c in range(W)]
            for r in range(H)
        ]
        self.grad = [[[0.0] * D for _ in range(W)] for _ in range(H)]

    def coord(self, pixel):
        return divmod(int(pixel), self.W)

    def pixel_id(self, r, c):
        return int(r) * self.W + int(c)

    def feature(self, r, c):
        return self.feature_grid[int(r)][int(c)]

    def gradient(self):
        return Gradient(self.grad)

    def gradient_tensor(self):
        return _tensor((self.H, self.W, self.D), _flatten(self.grad))


def build_edges(grid):
    """All horizontal/vertical grid edges with inner-product scores.

    Endpoints are normalized so the earlier row-major coordinate is stored as
    ``u``; the coordinate tie key is therefore unique and canonical.
    """
    edges = []
    H, W = grid.H, grid.W
    fg = grid.feature_grid
    for r in range(H):
        for c in range(W):
            fu = fg[r][c]
            u = r * W + c
            if c + 1 < W:
                fv = fg[r][c + 1]
                score = sum(a * b for a, b in zip(fu, fv))
                key = ((r, c), (r, c + 1))
                edges.append(Edge(u, u + 1, r, c, r, c + 1, score, key))
            if r + 1 < H:
                fv = fg[r + 1][c]
                score = sum(a * b for a, b in zip(fu, fv))
                key = ((r, c), (r + 1, c))
                edges.append(Edge(u, u + W, r, c, r + 1, c, score, key))
    edges.sort(key=lambda edge: edge.order_key)
    return tuple(edges)


def _lca_in_reconstruction_tree(parent, a, b):
    ancestors = set()
    node = a
    while node != -1:
        ancestors.add(node)
        node = parent[node]
    node = b
    while node not in ancestors:
        node = parent[node]
    return node


def bottleneck_connections(grid, pairs):
    """Compute the canonical bottleneck connection for each pixel pair.

    ``pairs`` is an iterable of ``(a, b)`` flat pixel ids (order irrelevant;
    endpoints are normalized).  Returns a tuple of :class:`PairConnection` in
    the same order.  The selected edge is the Kruskal reconstruction-tree LCA
    merge edge under the total edge order from the spec.
    """
    n = grid.H * grid.W
    normalized = []
    for pair in pairs:
        a, b = int(pair[0]), int(pair[1])
        if not (0 <= a < n and 0 <= b < n):
            raise IndexError('pixel pair index out of range')
        if a == b:
            raise ValueError('connectivity pairs must contain two distinct pixels')
        ra, ca = divmod(a, grid.W)
        rb, cb = divmod(b, grid.W)
        if (rb, cb) < (ra, ca):
            a, b = b, a
            ra, ca, rb, cb = rb, cb, ra, ca
        normalized.append((a, b, ra, ca, rb, cb))

    edges = build_edges(grid)

    dsu = list(range(n))

    def find(x):
        root = x
        while dsu[root] != root:
            root = dsu[root]
        while dsu[x] != x:
            nxt = dsu[x]
            dsu[x] = root
            x = nxt
        return root

    capacity = 2 * n
    tree_parent = [-1] * capacity
    merge_edge = [None] * capacity
    merge_score = [0.0] * capacity
    component_root = list(range(n))
    next_node = n

    for edge in edges:
        ra_root = find(edge.u)
        rb_root = find(edge.v)
        if ra_root == rb_root:
            continue
        node = next_node
        next_node += 1
        left = component_root[ra_root]
        right = component_root[rb_root]
        tree_parent[left] = node
        tree_parent[right] = node
        merge_edge[node] = edge
        merge_score[node] = edge.score
        dsu[rb_root] = ra_root
        component_root[ra_root] = node

    connections = []
    for term_index, (a, b, ra, ca, rb, cb) in enumerate(normalized):
        node = _lca_in_reconstruction_tree(tree_parent, a, b)
        edge = merge_edge[node]
        if edge is None:  # pragma: no cover - distinct leaves always merge
            raise RuntimeError('failed to resolve bottleneck edge')
        connections.append(PairConnection(
            a=a, b=b, ra=ra, ca=ca, rb=cb, cb=cb,
            score=merge_score[node], edge=edge, term_index=term_index))
    return tuple(connections)


def route_gradients(grid, connections, labels, term_count):
    """Accumulate MSE gradients onto the selected bottleneck edge endpoints.

    Returns the sum of squared errors for the terms.  ``term_count`` is the
    total number of terms in the whole batch (so the mean derivative uses the
    full-batch denominator).
    """
    if term_count <= 0:
        raise ValueError('term_count must be positive')
    sse = 0.0
    fg = grid.feature_grid
    for connection, label in zip(connections, labels):
        y = float(label)
        connection.label = y
        error = connection.score - y
        sse += error * error
        upstream = 2.0 * error / term_count
        edge = connection.edge
        fu = fg[edge.ru][edge.cu]
        fv = fg[edge.rv][edge.cv]
        gu = grid.grad[edge.ru][edge.cu]
        gv = grid.grad[edge.rv][edge.cv]
        for k in range(grid.D):
            gu[k] += upstream * fv[k]
            gv[k] += upstream * fu[k]
    return sse


def connectivity_grid(grid, pairs, labels, *, reduction='mean'):
    """Single-grid convenience entry: pairs are flat-id pairs, labels aligned.

    Returns a :class:`ConnectivityResult` with loss, connections and the
    canonical gradient buffer of the grid.
    """
    pairs = tuple(pairs)
    labels = tuple(float(y) for y in labels)
    if len(labels) != len(pairs):
        raise ValueError('pairs and labels must have the same length')
    connections = bottleneck_connections(grid, pairs)
    sse = route_gradients(grid, connections, labels, len(pairs))
    if reduction == 'mean':
        loss = sse / len(pairs) if pairs else 0.0
    elif reduction == 'sum':
        loss = sse
    elif reduction == 'none':
        loss = tuple((c.score - y) ** 2 for c, y in zip(connections, labels))
    else:
        raise ValueError("reduction must be 'mean', 'sum' or 'none'")
    return ConnectivityResult(grid=grid, loss=loss, connections=connections,
                              reduction=reduction)


@dataclass(slots=True)
class ConnectivityResult:
    grid: Grid
    loss: float | tuple
    connections: tuple
    reduction: str = 'mean'

    @property
    def scores(self):
        return tuple(c.score for c in self.connections)

    @property
    def labels(self):
        return tuple(c.label for c in self.connections)

    @property
    def selected_edges(self):
        return tuple(c.edge for c in self.connections)

    @property
    def grad(self):
        return self.grid.gradient()

    def grad_tensor(self):
        return self.grid.gradient_tensor()


# ---------------------------------------------------------------------------
# Feature normalization: features -> grids
# ---------------------------------------------------------------------------

def _reader_from_tensor(view, H, W, D, *, channels_first=False, batch=None):
    if channels_first:
        if batch is None:
            return lambda r, c, k: float(view.at(k, r, c))
        return lambda r, c, k, b=batch: float(view.at(b, k, r, c))
    if batch is None:
        return lambda r, c, k: float(view.at(r, c, k))
    return lambda r, c, k, b=batch: float(view.at(b, r, c, k))


def _reader_from_nested(data, H, W, D, *, channels_first=False, batch=None):
    if channels_first:
        if batch is None:
            return lambda r, c, k: float(data[k][r][c])
        return lambda r, c, k, b=batch: float(data[b][k][r][c])
    if batch is None:
        return lambda r, c, k: float(data[r][c][k])
    return lambda r, c, k, b=batch: float(data[b][r][c][k])


def _normalize_origins(origins, count):
    if _is_tensor_like(origins) or _is_array_like(origins):
        shape = _shape_of(origins)
        if len(shape) == 2 and shape[1] == 2:
            origins = [(_at(origins, i, 0), _at(origins, i, 1)) for i in range(shape[0])]
        else:
            origins = _flatten(origins)
            origins = [tuple(origins[i:i + 2]) for i in range(0, len(origins), 2)]
    origins = tuple((int(o[0]), int(o[1])) for o in origins)
    if count is not None and len(origins) != count:
        raise ValueError('one origin per tile is required')
    if any(r < 0 or c < 0 for r, c in origins):
        raise ValueError('origins must be nonnegative (row, col) pairs')
    return origins


def _build_grids(features, kw):
    """Return ``(grids, export)``; grids are canonical :class:`Grid` objects
    in batch order and export carries tile/layout mapping info."""
    channels_first = bool(kw.get('channels_first', False)
                          or kw.get('channel_layout') == 'chw')
    image_shape = kw.get('image_shape') or kw.get('spatial_shape')
    tile_origins = kw.get('tile_origins') or kw.get('origins') or kw.get('tile_origin')
    tile_size = kw.get('tile_size') or kw.get('block_shape')
    block_layout = kw.get('block_layout', 'grid_block')
    tiles_kw = kw.get('tiles')

    # Case 1: array-like / stridequay Tensor.
    if _is_tensor_like(features) or _is_array_like(features):
        shape = tuple(int(n) for n in _shape_of(features))

        # Stacked tiles: (K, TH, TW, D) plus one origin per tile.
        if tile_origins is not None and len(shape) == 4 and tile_size is None \
                and shape[-1] != 1 and _looks_stacked_tiles(shape):
            origins = _normalize_origins(tile_origins, shape[0])
            return [_build_stacked_tile_grid(features, shape, origins)], \
                {'kind': 'tiles_stacked', 'tensor': features, 'origins': origins}

        # Blocked tensor: (GH, GW, TH, TW, D) or (GH, TH, GW, TW, D).
        if tile_size is not None and len(shape) == 5:
            grid = _build_block_grid(features, shape, tile_size, block_layout)
            return [grid], {'kind': 'block', 'tensor': features,
                            'shape': (grid.H, grid.W, grid.D)}

        # Flattened pixels: (H*W, D) with explicit image_shape=(H, W).
        if image_shape is not None and len(shape) == 2:
            H, W = int(image_shape[0]), int(image_shape[1])
            if shape[0] != H * W:
                raise ValueError('flattened feature row count must equal H*W')
            D = shape[1]

            def reader(r, c, k, obj=features, w=W):
                return _at(obj, r * w + c, k)

            return [Grid(H, W, D, reader)], {'kind': 'tensor_flat', 'tensor': features,
                                              'shape': (H, W, D)}

        if len(shape) == 3:
            if channels_first:
                D, H, W = shape
                reader = (_reader_from_tensor(features, H, W, D, channels_first=True)
                          if _is_tensor_like(features)
                          else _reader_from_nested(features, H, W, D, channels_first=True))
            else:
                H, W, D = shape
                reader = (_reader_from_tensor(features, H, W, D)
                          if _is_tensor_like(features)
                          else _reader_from_nested(features, H, W, D))
            return [Grid(H, W, D, reader)], {'kind': 'tensor', 'tensor': features,
                                              'shape': (H, W, D)}

        if len(shape) == 4:
            grids = []
            if channels_first:
                B, D, H, W = shape
                for b in range(B):
                    reader = (_reader_from_tensor(features, H, W, D, channels_first=True, batch=b)
                              if _is_tensor_like(features)
                              else _reader_from_nested(features, H, W, D,
                                                       channels_first=True, batch=b))
                    grids.append(Grid(H, W, D, reader, name=f'b{b}'))
                semantic = (B, H, W, D)
            else:
                B, H, W, D = shape
                for b in range(B):
                    reader = (_reader_from_tensor(features, H, W, D, batch=b)
                              if _is_tensor_like(features)
                              else _reader_from_nested(features, H, W, D, batch=b))
                    grids.append(Grid(H, W, D, reader, name=f'b{b}'))
                semantic = (B, H, W, D)
            return grids, {'kind': 'tensor_batch', 'tensor': features, 'shape': semantic}

        if len(shape) == 2:
            H, W = shape
            reader = lambda r, c, k, obj=features: _at(obj, r, c)
            return [Grid(H, W, 1, reader)], {'kind': 'tensor', 'tensor': features,
                                              'shape': (H, W, 1)}
        raise ValueError(f'unsupported feature array rank {len(shape)}')

    # Case 2: explicit tiles keyword.
    if tiles_kw is not None:
        if tile_origins is None:
            raise ValueError('tiles= requires origins=[(row, col), ...]')
        return _build_tile_grids(tiles_kw, tile_origins, kw)

    # Case 3: plain sequence.
    if isinstance(features, (list, tuple)):
        if tile_origins is not None:
            return _build_tile_grids(features, tile_origins, kw)
        depth = _nested_depth(features)
        shape = _shape_of(features)
        explicit_shape = kw.get('shape') or kw.get('features_shape')
        if explicit_shape is not None:
            sem = tuple(int(n) for n in explicit_shape)
            return _grids_from_nested_shape(features, sem, channels_first), \
                {'kind': 'nested', 'shape': sem}
        if depth == 4 and len(shape) == 4:
            return _grids_from_nested_shape(features, shape, channels_first), \
                {'kind': 'nested_batch', 'shape': shape}
        if depth == 3 and len(shape) == 3:
            if channels_first:
                D, H, W = shape
                return [Grid(H, W, D,
                             _reader_from_nested(features, H, W, D, channels_first=True))], \
                    {'kind': 'nested', 'shape': (H, W, D)}
            H, W, D = shape
            return [Grid(H, W, D, _reader_from_nested(features, H, W, D))], \
                {'kind': 'nested', 'shape': (H, W, D)}
        if depth == 2 and len(shape) == 2:
            H, W = shape
            return [Grid(H, W, 1, lambda r, c, k, d=features: float(d[r][c]))], \
                {'kind': 'nested', 'shape': (H, W, 1)}
        # Sequence of per-image tensors / nested images.
        grids = []
        for item in features:
            item_grids, _ = _build_grids(item, kw)
            grids.extend(item_grids)
        if grids:
            return grids, {'kind': 'sequence_batch',
                           'shape': tuple((g.H, g.W, g.D) for g in grids)}
        raise ValueError('unsupported feature sequence layout')

    raise TypeError('features must be a stridequay Tensor, array-like, nested sequence, '
                    'or a sequence of tiles with origins')


def _looks_stacked_tiles(shape):
    # (K, TH, TW, D): cannot be a batch (B,H,W,D) when origins are supplied;
    # the caller asked for tile origins, so interpret it as stacked tiles.
    return len(shape) == 4


def _grids_from_nested_shape(data, shape, channels_first):
    if len(shape) == 4:
        B = shape[0]
        grids = []
        if channels_first:
            _, D, H, W = shape
            for b in range(B):
                grids.append(Grid(H, W, D,
                                  _reader_from_nested(data, H, W, D,
                                                       channels_first=True, batch=b),
                                  name=f'b{b}'))
        else:
            _, H, W, D = shape
            for b in range(B):
                grids.append(Grid(H, W, D,
                                  _reader_from_nested(data, H, W, D, batch=b),
                                  name=f'b{b}'))
        return grids
    if len(shape) == 3:
        if channels_first:
            D, H, W = shape
            return [Grid(H, W, D,
                         _reader_from_nested(data, H, W, D, channels_first=True))]
        H, W, D = shape
        return [Grid(H, W, D, _reader_from_nested(data, H, W, D))]
    if len(shape) == 2:
        H, W = shape
        return [Grid(H, W, 1, lambda r, c, k, d=data: float(d[r][c]))]
    raise ValueError('unsupported explicit feature shape')


def _build_stacked_tile_grid(tensor, shape, origins):
    K, th, tw, D = shape
    if len(origins) != K:
        raise ValueError('one origin per stacked tile is required')
    H = max(r + th for r, c in origins)
    W = max(c + tw for r, c in origins)
    owner = [[None] * W for _ in range(H)]
    for t, (or_, oc) in enumerate(origins):
        for lr in range(th):
            for lc in range(tw):
                gr, gc = or_ + lr, oc + lc
                if 0 <= gr < H and 0 <= gc < W and owner[gr][gc] is None:
                    owner[gr][gc] = (t, lr, lc)
    if any(owner[r][c] is None for r in range(H) for c in range(W)):
        raise ValueError('stacked tiles do not cover the full image')

    def reader(r, c, k):
        t, lr, lc = owner[r][c]
        return _at(tensor, t, lr, lc, k)

    grid = Grid(H, W, D, reader, name='stacked-tiles')
    return grid


def _tile_reader(item, shape3, channels_first):
    """Build a ``(lr, lc, k)`` reader for one tile item."""
    if _is_tensor_like(item) or _is_array_like(item):
        sh = _shape_of(item)
        if channels_first and len(sh) == 3:
            return lambda lr, lc, k, it=item: _at(it, k, lr, lc), sh
        if len(sh) == 3:
            return lambda lr, lc, k, it=item: _at(it, lr, lc, k), sh
        return lambda lr, lc, k, it=item: _at(it, lr, lc), sh + (1,)
    depth = _nested_depth(item)
    if channels_first and depth == 3:
        return lambda lr, lc, k, it=item: float(it[k][lr][lc]), _shape_of(item)
    if depth == 3:
        return lambda lr, lc, k, it=item: float(it[lr][lc][k]), _shape_of(item)
    if depth == 2:
        return lambda lr, lc, k, it=item: float(it[lr][lc]), _shape_of(item) + (1,)
    raise ValueError('tile features must be rank-2 (th, tw) or rank-3 (th, tw, D)')


def _build_tile_grids(tile_items, origins, kw):
    origins = _normalize_origins(origins, len(tile_items))
    channels_first = bool(kw.get('channels_first', False)
                          or kw.get('channel_layout') == 'chw')
    explicit_image = kw.get('image_shape') or kw.get('spatial_shape')

    tiles = []
    max_r = max_c = 0
    max_d = None
    for item, origin in zip(tile_items, origins):
        reader, shape = _tile_reader(item, None, channels_first)
        if len(shape) == 3:
            if channels_first:
                D, th, tw = shape
            else:
                th, tw, D = shape
        else:
            th, tw = shape[0], shape[1]
            D = 1
        or_, oc = origin
        tiles.append({'origin': origin, 'shape': (th, tw, D), 'reader': reader, 'item': item})
        max_r = max(max_r, or_ + th)
        max_c = max(max_c, oc + tw)
        max_d = D if max_d is None else max_d
    if max_d is None:
        raise ValueError('no tiles provided')
    if any(t['shape'][2] != max_d for t in tiles):
        raise ValueError('all tiles must share the feature channel dimension')
    H, W = (int(explicit_image[0]), int(explicit_image[1])) if explicit_image else (max_r, max_c)
    if H < max_r or W < max_c:
        raise ValueError('image_shape is smaller than the tiled coverage')

    owner = [[None] * W for _ in range(H)]
    for tile_index, tile in enumerate(tiles):
        or_, oc = tile['origin']
        th, tw, _ = tile['shape']
        for lr in range(th):
            for lc in range(tw):
                gr, gc = or_ + lr, oc + lc
                if gr >= H or gc >= W:
                    continue
                if owner[gr][gc] is None:  # first owner wins on redundant overlap
                    owner[gr][gc] = (tile_index, lr, lc)
    missing = [(r, c) for r in range(H) for c in range(W) if owner[r][c] is None]
    if missing:
        r, c = missing[0]
        raise ValueError(f'tiles do not cover pixel ({r}, {c}) of the image')

    def global_reader(r, c, k):
        tile_index, lr, lc = owner[r][c]
        return tiles[tile_index]['reader'](lr, lc, k)

    grid = Grid(H, W, max_d, global_reader, name='tiled')
    return [grid], {'kind': 'tiles', 'tiles': tiles, 'owner': owner,
                    'shape': (H, W, max_d)}


def _build_block_grid(tensor, shape, tile_size, block_layout):
    th, tw = int(tile_size[0]), int(tile_size[1])
    if block_layout == 'grid_block':
        GH, GW, TH, TW, D = shape
        if (TH, TW) != (th, tw):
            raise ValueError('tile_size does not match block axes')

        def reader(r, c, k):
            gh, lr = divmod(r, th)
            gw, lc = divmod(c, tw)
            return _at(tensor, gh, gw, lr, lc, k)
    elif block_layout == 'block_grid':
        GH, TH, GW, TW, D = shape
        if (TH, TW) != (th, tw):
            raise ValueError('tile_size does not match block axes')

        def reader(r, c, k):
            gh, lr = divmod(r, th)
            gw, lc = divmod(c, tw)
            return _at(tensor, gh, lr, gw, lc, k)
    else:
        raise ValueError("block_layout must be 'grid_block' or 'block_grid'")
    return Grid(GH * th, GW * tw, D, reader, name='block')


# ---------------------------------------------------------------------------
# Pair / label classification and resolution
# ---------------------------------------------------------------------------

def _normalize_coord_pair(pair, W):
    """Normalize one pair into ``((r1,c1),(r2,c2))`` global coordinates."""
    if _is_tensor_like(pair) or _is_array_like(pair):
        pair = tuple(_flatten(pair))
    if isinstance(pair, (list, tuple)) and len(pair) == 2:
        first, second = pair
        if _is_number(first) and _is_number(second):
            return (divmod(int(first), W), divmod(int(second), W))
        if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)) \
                and len(first) == 2 and len(second) == 2:
            return ((int(first[0]), int(first[1])), (int(second[0]), int(second[1])))
    if isinstance(pair, (list, tuple)) and len(pair) == 4 and all(_is_number(x) for x in pair):
        r1, c1, r2, c2 = (int(x) for x in pair)
        return ((r1, c1), (r2, c2))
    raise ValueError(f'cannot interpret pixel pair: {pair!r}')


def _looks_like_pair_item(item):
    if _is_tensor_like(item) or _is_array_like(item):
        return True
    if isinstance(item, (list, tuple)):
        if len(item) == 2:
            a, b = item
            if _is_number(a) and _is_number(b):
                return True
            if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
                return True
        if len(item) == 4 and all(_is_number(x) for x in item):
            return True
    return False


def _pair_kind(obj, H, W, B):
    """Return 'coord' | 'flat' | 'batch' | None for a pair specification."""
    if obj is None:
        return None
    if _is_tensor_like(obj) or _is_array_like(obj):
        shape = _shape_of(obj)
        if len(shape) == 3 and shape[1:] == (2, 2):
            return 'coord'
        if len(shape) == 4 and shape[2:] == (2, 2):
            return 'batch'
        if len(shape) == 2 and shape[1] in (2, 4):
            return 'flat'
        return None
    if isinstance(obj, (list, tuple)) and len(obj) > 0:
        if B > 1 and len(obj) == B and all(
                isinstance(item, (list, tuple))
                and (len(item) == 0 or _looks_like_pair_item(item[0]))
                for item in obj):
            return 'batch'
        if _looks_like_pair_item(obj[0]):
            first = obj[0]
            if isinstance(first, (list, tuple)) and len(first) == 2 \
                    and all(isinstance(x, (list, tuple)) for x in first):
                return 'coord'
            if isinstance(first, (list, tuple)) and len(first) == 4:
                return 'coord'
            return 'flat'
    return None


def _normalize_pairs(obj, H, W, B):
    """Return ``queries_by_grid`` (list[B] of coordinate-pair lists)."""
    kind = _pair_kind(obj, H, W, B)
    if kind == 'batch':
        if _is_tensor_like(obj) or _is_array_like(obj):
            shape = _shape_of(obj)
            out = []
            for b in range(shape[0]):
                out.append([((int(_at(obj, b, p, 0, 0)), int(_at(obj, b, p, 0, 1))),
                              (int(_at(obj, b, p, 1, 0)), int(_at(obj, b, p, 1, 1))))
                             for p in range(shape[1])])
            return out
        return [[_normalize_coord_pair(p, W) for p in item] for item in obj]

    if kind == 'coord':
        if _is_tensor_like(obj) or _is_array_like(obj):
            shape = _shape_of(obj)
            if len(shape) == 3 and shape[1:] == (2, 2):
                single = [((int(_at(obj, p, 0, 0)), int(_at(obj, p, 0, 1))),
                           (int(_at(obj, p, 1, 0)), int(_at(obj, p, 1, 1))))
                          for p in range(shape[0])]
            else:  # (P, 4)
                flat = _flatten(obj)
                single = [_normalize_coord_pair(flat[i * 4:(i + 1) * 4], W)
                          for i in range(shape[0])]
        else:
            single = [_normalize_coord_pair(p, W) for p in obj]
        return [list(single) for _ in range(B)] if B > 1 else [single]

    if kind == 'flat':
        if _is_tensor_like(obj) or _is_array_like(obj):
            shape = _shape_of(obj)
            flat = _flatten(obj)
            width = shape[1]
            raw = [tuple(flat[i * width:(i + 1) * width]) for i in range(shape[0])]
        else:
            raw = list(obj)
        single = [_normalize_coord_pair(p, W) for p in raw]
        return [list(single) for _ in range(B)] if B > 1 else [single]

    raise ValueError('could not interpret pair specification')


def _label_kind(obj, H, W, N, B):
    """Classify a label object; returns ``(kind, data)`` or ``None``.

    kinds: vec, vec_batch, map, map_batch, matrix, matrix_batch.
    """
    if obj is None:
        return None
    if _is_tensor_like(obj) or _is_array_like(obj):
        shape = _shape_of(obj)
        if len(shape) == 1:
            return ('vec', [float(v) for v in _flatten(obj)])
        if len(shape) == 2 and shape == (H, W):
            return ('map', [[_at(obj, r, c) for c in range(W)] for r in range(H)])
        if len(shape) == 2 and shape == (N, N):
            return ('matrix', [[_at(obj, i, j) for j in range(N)] for i in range(N)])
        if len(shape) == 2 and B > 1 and shape[0] == B:
            return ('vec_batch', [[_at(obj, b, p) for p in range(shape[1])] for b in range(B)])
        if len(shape) == 3 and shape[1:] == (H, W):
            return ('map_batch',
                    [[[_at(obj, b, r, c) for c in range(W)] for r in range(H)]
                     for b in range(shape[0])])
        if len(shape) == 3 and shape[1:] == (N, N):
            return ('matrix_batch',
                    [[[_at(obj, b, i, j) for j in range(N)] for i in range(N)]
                     for b in range(shape[0])])
        return None

    if isinstance(obj, (list, tuple)):
        depth = _nested_depth(obj)
        if depth == 1 and _is_number_sequence(obj):
            return ('vec', [float(x) for x in obj])
        if depth == 2:
            rows = obj
            if len(rows) == H and all(isinstance(row, (list, tuple)) and len(row) == W
                                      and all(_is_number(x) for x in row) for row in rows):
                return ('map', [[float(x) for x in row] for row in rows])
            if len(rows) == N and all(isinstance(row, (list, tuple)) and len(row) == N
                                      and all(_is_number(x) for x in row) for row in rows):
                return ('matrix', [[float(x) for x in row] for row in rows])
            if B > 1 and len(rows) == B and all(_is_number_sequence(row) for row in rows):
                return ('vec_batch', [[float(x) for x in row] for row in rows])
        if depth == 3 and len(obj) == B:
            first = obj[0]
            if isinstance(first, (list, tuple)) and len(first) == H and all(
                    isinstance(row, (list, tuple)) and len(row) == W for row in first):
                return ('map_batch',
                        [[[float(x) for x in row] for row in img] for img in obj])
            if isinstance(first, (list, tuple)) and len(first) == N and all(
                    isinstance(row, (list, tuple)) and len(row) == N for row in first):
                return ('matrix_batch',
                        [[[float(x) for x in row] for row in mat] for mat in obj])
            if all(isinstance(row, (list, tuple)) and _is_number_sequence(row) for row in first):
                return ('vec_batch', [[float(x) for x in vec] for vec in obj])
    return None


def _canonical_all_pairs(H, W):
    """All unordered pixel pairs in row-major flat-id order."""
    pairs = []
    for r in range(H):
        for c in range(W):
            for cc in range(c + 1, W):
                pairs.append(((r, c), (r, cc)))
            for rr in range(r + 1, H):
                for cc in range(W):
                    pairs.append(((r, c), (rr, cc)))
    return pairs


def _split_vector(values, queries_by_grid):
    out = []
    offset = 0
    for queries in queries_by_grid:
        count = len(queries)
        out.append([float(v) for v in values[offset:offset + count]])
        offset += count
    return out


def _matrix_pairs_and_labels(matrix, W):
    n = len(matrix)
    pairs, labels = [], []
    for i in range(n):
        ri, ci = divmod(i, W)
        for j in range(i + 1, n):
            rj, cj = divmod(j, W)
            pairs.append(((ri, ci), (rj, cj)))
            labels.append(float(matrix[i][j]))
    return pairs, labels


def _matrix_labels_for_coord_pairs(matrix, queries, W):
    return [float(matrix[r1 * W + c1][r2 * W + c2]) for (r1, c1), (r2, c2) in queries]


def _map_labels(map_data, queries):
    return [1.0 if map_data[r1][c1] == map_data[r2][c2] else 0.0
            for (r1, c1), (r2, c2) in queries]


def _align_labels(label_obj, label_class, queries_by_grid, H, W, N, B):
    """Align label objects to already-resolved per-grid queries.

    Count-based interpretation is tried first so that a batch of per-image
    label vectors is not mistaken for a ``(H, W)`` label map when their
    lengths happen to coincide.
    """
    per_grid_counts = [len(q) for q in queries_by_grid]
    total = sum(per_grid_counts)

    # Array / tensor labels.
    if _is_tensor_like(label_obj) or _is_array_like(label_obj):
        shape = _shape_of(label_obj)
        if len(shape) == 1:
            values = [float(v) for v in _flatten(label_obj)]
            if len(values) != total:
                raise ValueError(f'label count {len(values)} does not match pair count {total}')
            return _split_vector(values, queries_by_grid)
        if len(shape) == 2 and B > 1 and shape[0] == B and shape[1] == per_grid_counts[0] \
                and all(n == per_grid_counts[0] for n in per_grid_counts):
            return [[_at(label_obj, b, p) for p in range(shape[1])] for b in range(B)]
        # Fall through to structural classification (maps / matrices).

    # Plain sequence labels.
    if isinstance(label_obj, (list, tuple)):
        depth = _nested_depth(label_obj)
        if depth == 1 and _is_number_sequence(label_obj):
            values = [float(x) for x in label_obj]
            if len(values) == total:
                return _split_vector(values, queries_by_grid)
            if B == 1 and len(values) == per_grid_counts[0]:
                return [values]
            raise ValueError(f'label count {len(values)} does not match pair count {total}')
        if B > 1 and len(label_obj) == B and all(_is_number_sequence(item) for item in label_obj):
            aligned = []
            for b, vec in enumerate(label_obj):
                if len(vec) != per_grid_counts[b]:
                    raise ValueError(
                        f'batch item {b}: {len(vec)} labels for {per_grid_counts[b]} pairs')
                aligned.append([float(x) for x in vec])
            return aligned

    if label_class is None:
        raise ValueError('connectivity_loss requires same-region labels (0/1) aligned with pairs')
    kind, data = label_class
    if kind == 'vec':
        if len(data) == total:
            return _split_vector(data, queries_by_grid)
        if B == 1 and len(data) == per_grid_counts[0]:
            return [data]
        raise ValueError(f'label count {len(data)} does not match pair count {total}')
    if kind == 'vec_batch':
        if len(data) != B:
            raise ValueError('batched labels must have one vector per image')
        aligned = [[float(y) for y in vec] for vec in data]
        for b, labs in enumerate(aligned):
            if len(labs) != per_grid_counts[b]:
                raise ValueError(f'label/pair count mismatch in batch item {b}')
        return aligned
    if kind == 'map':
        if B != 1:
            raise ValueError('a single label map requires a single image')
        return [_map_labels(data, queries_by_grid[0])]
    if kind == 'map_batch':
        if len(data) != B:
            raise ValueError('batched label maps must have one map per image')
        return [_map_labels(m, q) for m, q in zip(data, queries_by_grid)]
    if kind == 'matrix':
        return [_matrix_labels_for_coord_pairs(data, queries_by_grid[b], W) for b in range(B)]
    if kind == 'matrix_batch':
        return [_matrix_labels_for_coord_pairs(m, q, W)
                for m, q in zip(data, queries_by_grid)]
    raise ValueError(f'unsupported label form {kind}')


def _resolve_problem(features, labels, pairs, args, kw, *, require_labels=True):
    grids, export = _build_grids(features, kw)
    B = len(grids)
    H, W = grids[0].H, grids[0].W
    if any(g.H != H or g.W != W for g in grids):
        raise ValueError('all batch images must share H and W')
    N = H * W

    # Role-bound objects (parameter names / documented keyword aliases).
    role_pair = pairs
    role_label = labels
    for alias in PAIR_KWARGS:
        if alias == 'pairs':
            continue
        if kw.get(alias) is not None:
            if role_pair is None:
                role_pair = kw[alias]
    for alias in LABEL_KWARGS:
        if alias == 'labels':
            continue
        if kw.get(alias) is not None and role_label is None:
            role_label = kw[alias]

    extra = list(args)

    # Resolve an explicit pair object, allowing reversed positional order
    # (caller passed (pairs, labels) while the signature names the 2nd
    # positional `labels`).
    pair_obj = None
    if role_pair is not None and _pair_kind(role_pair, H, W, B) is not None:
        pair_obj = role_pair
    elif role_label is not None and _pair_kind(role_label, H, W, B) is not None \
            and _label_kind(role_label, H, W, N, B) is None:
        pair_obj = role_label
        role_label = None
    else:
        for obj in extra:
            if _pair_kind(obj, H, W, B) is not None:
                pair_obj = obj
                break

    # Resolve a label object from role label / extras / remaining candidates.
    label_obj = None
    label_class = None
    if role_label is not None:
        label_class = _label_kind(role_label, H, W, N, B)
        if label_class is not None:
            label_obj = role_label
    if label_obj is None:
        pool = [o for o in [*extra, role_pair, role_label] if o is not None and o is not pair_obj]
        for obj in pool:
            classified = _label_kind(obj, H, W, N, B)
            if classified is not None:
                label_obj = obj
                label_class = classified
                break

    queries_by_grid = None
    labels_by_grid = None

    # --- Pairs from an explicit pair specification ---
    if pair_obj is not None:
        queries_by_grid = _normalize_pairs(pair_obj, H, W, B)
        if len(queries_by_grid) != B:
            if len(queries_by_grid) == 1 and B > 1:
                queries_by_grid = queries_by_grid * B
            else:
                raise ValueError('pair specification batch count does not match features')

    # --- Pairs derived from a label map / matrix / vector ---
    if queries_by_grid is None and label_class is not None:
        kind, data = label_class
        if kind == 'map':
            queries_by_grid = [_canonical_all_pairs(H, W) for _ in range(B)]
            labels_by_grid = [_map_labels(data, queries_by_grid[b]) for b in range(B)]
        elif kind == 'map_batch':
            if len(data) != B:
                raise ValueError('batched label maps must have one map per image')
            queries_by_grid = [_canonical_all_pairs(H, W) for _ in range(B)]
            labels_by_grid = [_map_labels(m, q) for m, q in zip(data, queries_by_grid)]
        elif kind == 'matrix':
            q, y = _matrix_pairs_and_labels(data, W)
            queries_by_grid = [q for _ in range(B)]
            labels_by_grid = [list(y) for _ in range(B)]
        elif kind == 'matrix_batch':
            if len(data) != B:
                raise ValueError('batched pair matrices must have one matrix per image')
            queries_by_grid, labels_by_grid = [], []
            for mat in data:
                q, y = _matrix_pairs_and_labels(mat, W)
                queries_by_grid.append(q)
                labels_by_grid.append(y)
        elif kind == 'vec':
            queries_by_grid = [_canonical_all_pairs(H, W) for _ in range(B)]
            expected = sum(len(q) for q in queries_by_grid)
            if len(data) != expected:
                raise ValueError(
                    f'label vector length {len(data)} does not match {expected} '
                    'canonical pixel pairs; pass pairs= explicitly for a subset')
            labels_by_grid = _split_vector(data, queries_by_grid)
        elif kind == 'vec_batch':
            queries_by_grid = [_canonical_all_pairs(H, W) for _ in range(B)]
            if len(data) != B or any(len(v) != len(q) for v, q in zip(data, queries_by_grid)):
                raise ValueError('batched label vectors must align with canonical pairs')
            labels_by_grid = [[float(y) for y in vec] for vec in data]

    if queries_by_grid is None:
        raise ValueError(
            'could not resolve pixel pairs: pass pairs= as coordinate/flat-id pairs, '
            'a same-region label map, or a pair label matrix')

    # --- Labels aligned with explicit pairs ---
    if labels_by_grid is None and require_labels:
        labels_by_grid = _align_labels(
            label_obj, label_class, queries_by_grid, H, W, N, B)

    if require_labels:
        if labels_by_grid is None or len(labels_by_grid) != B:
            raise ValueError('could not align labels with the resolved pairs')
        for labs in labels_by_grid:
            for y in labs:
                if float(y) not in (0.0, 1.0):
                    raise ValueError('same-region labels must be 0 (different) or 1 (same)')
        labels_by_grid = [[float(y) for y in labs] for labs in labels_by_grid]

    return grids, queries_by_grid, labels_by_grid, export


# ---------------------------------------------------------------------------
# High-level API
# ---------------------------------------------------------------------------

class LossResult:
    """Result of :func:`connectivity_loss`.

    Supports attribute access (``result.loss``, ``result.scores``,
    ``result.grad``), mapping access (``result['loss']``), tuple unpacking
    (``loss, grad = result``) and numeric coercion (``float(result)``).
    """

    __slots__ = ('loss', 'scores', 'labels', 'pairs', 'selected_edges',
                 'grad', 'grad_tensor', 'grad_nested', 'per_image',
                 'tile_gradients', 'term_count', 'reduction', 'export')

    def __init__(self, *, loss, scores, labels, pairs, selected_edges, grad,
                 grad_tensor, grad_nested, per_image, tile_gradients,
                 term_count, reduction, export):
        self.loss = loss
        self.scores = tuple(scores)
        self.labels = tuple(labels)
        self.pairs = tuple(pairs)
        self.selected_edges = tuple(selected_edges)
        self.grad = grad
        self.grad_tensor = grad_tensor
        self.grad_nested = grad_nested
        self.per_image = tuple(per_image)
        self.tile_gradients = tile_gradients
        self.term_count = term_count
        self.reduction = reduction
        self.export = export

    def __float__(self):
        if not isinstance(self.loss, (int, float)):
            raise TypeError('loss is not a scalar under reduction="none"')
        return float(self.loss)

    def __abs__(self):
        return abs(float(self))

    def __sub__(self, other):
        return float(self) - float(other)

    def __rsub__(self, other):
        return float(other) - float(self)

    def __eq__(self, other):
        try:
            return abs(float(self) - float(other)) < 1e-12
        except (TypeError, ValueError):
            return NotImplemented

    def __iter__(self):
        yield self.loss
        yield self.grad

    def __getitem__(self, key):
        if isinstance(key, int):
            return (self.loss, self.grad)[key]
        mapping = {
            'loss': self.loss,
            'scores': self.scores,
            'connectivity_scores': self.scores,
            'labels': self.labels,
            'pair_labels': self.labels,
            'pairs': self.pairs,
            'selected_edges': self.selected_edges,
            'edges': self.selected_edges,
            'grad': self.grad,
            'gradient': self.grad,
            'grad_tensor': self.grad_tensor,
            'grad_nested': self.grad_nested,
            'tile_gradients': self.tile_gradients,
            'per_image': self.per_image,
            'term_count': self.term_count,
        }
        if key in mapping:
            return mapping[key]
        raise KeyError(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __repr__(self):
        return f'LossResult(loss={self.loss!r}, terms={self.term_count})'


def connectivity_loss(features=None, labels=None, pairs=None, *args, **kwargs):
    """Compute the full-batch bottleneck connectivity MSE loss and gradients.

    Flexible input contract (all forms are accepted):

    * ``features``: a ``stridequay.Tensor`` / array-like / nested sequence of
      shape ``(H, W, D)`` or ``(B, H, W, D)`` (channels last by default; pass
      ``channels_first=True`` for ``(D, H, W)`` / ``(B, D, H, W)``).  Any
      layout (slices, permutes, negative strides, reshaped views) is read
      through its own mapping to original coordinates.
    * Tiled features: pass a list/tuple of tile tensors/sequences together
      with ``origins=[(r, c), ...]`` (the global top-left coordinate of each
      tile), a stacked ``(K, TH, TW, D)`` tensor with ``origins``, or a
      blocked ``(GH, GW, TH, TW, D)`` tensor with ``tile_size=(TH, TW)``.
      Seam edges are generated on the global grid.
    * ``pairs``: explicit pixel pairs as coordinate pairs
      ``(((r1,c1),(r2,c2)), ...)``, flat-id pairs ``((i,j), ...)``,
      four-tuples ``(r1,c1,r2,c2)``, or matching tensors; for batches pass a
      list of per-image pair lists (or a ``(B, P, 2, 2)`` tensor).
    * ``labels``: aligned 0/1 vector (same order as ``pairs``), a
      ``(H, W)`` / ``(B, H, W)`` same-region id map (pairs are then derived
      as all unordered pixel pairs with equality labels), or an ``(N, N)`` /
      ``(B, N, N)`` pair-label matrix.

    Positional calls ``connectivity_loss(features, pairs, labels)`` are
    classified by content when the roles are ambiguous.  Keyword aliases
    ``pair_indices`` / ``pair_coordinates`` / ``pair_labels`` / ``targets``
    are accepted.

    Returns a :class:`LossResult`; the canonical gradient is available as
    ``result.grad`` (dual nested/tensor-style buffer indexed by original
    coordinates) and ``result.grad_tensor`` (contiguous stridequay Tensor in
    semantic shape).
    """
    reduction = kwargs.pop('reduction', 'mean')
    if reduction not in ('mean', 'sum', 'none'):
        raise ValueError("reduction must be 'mean', 'sum' or 'none'")

    grids, queries_by_grid, labels_by_grid, export = _resolve_problem(
        features, labels, pairs, args, kwargs, require_labels=True)

    term_counts = [len(q) for q in queries_by_grid]
    term_count = sum(term_counts)
    if term_count == 0:
        raise ValueError('at least one pixel pair is required')

    all_scores = []
    all_labels_flat = []
    all_pairs_flat = []
    all_edges = []
    sse_total = 0.0
    per_image = []

    for b, grid in enumerate(grids):
        queries = queries_by_grid[b]
        labs = labels_by_grid[b]
        flat_pairs = [(grid.pixel_id(r1, c1), grid.pixel_id(r2, c2))
                      for (r1, c1), (r2, c2) in queries]
        connections = bottleneck_connections(grid, flat_pairs)
        sse = route_gradients(grid, connections, labs, term_count)
        sse_total += sse
        per_image.append(ConnectivityResult(
            grid=grid, loss=sse / term_counts[b], connections=connections,
            reduction='mean'))
        for query, conn in zip(queries, connections):
            all_pairs_flat.append((b, query[0], query[1]))
            all_scores.append(conn.score)
            all_labels_flat.append(float(conn.label))
            all_edges.append(conn.edge)

    if reduction == 'mean':
        loss = sse_total / term_count
    elif reduction == 'sum':
        loss = sse_total
    else:
        loss = tuple((c.score - float(c.label)) ** 2
                     for result in per_image for c in result.connections)

    if len(grids) == 1:
        grad = grids[0].gradient()
        grad_tensor = grids[0].gradient_tensor()
        grad_nested = grad.to_nested()
    else:
        combined = [[[component for component in pixel] for pixel in grid.grad]
                    for grid in grids]
        grad = Gradient(combined)
        grad_tensor = _tensor((len(grids), grids[0].H, grids[0].W, grids[0].D),
                              _flatten(combined))
        grad_nested = grad.to_nested()

    tile_gradients = _export_tile_gradients(export, grids[0] if len(grids) == 1 else None)

    return LossResult(
        loss=loss, scores=all_scores, labels=all_labels_flat,
        pairs=all_pairs_flat, selected_edges=all_edges,
        grad=grad, grad_tensor=grad_tensor, grad_nested=grad_nested,
        per_image=per_image, tile_gradients=tile_gradients,
        term_count=term_count, reduction=reduction, export=export)


def _export_tile_gradients(export, grid):
    if export.get('kind') != 'tiles' or grid is None:
        return None
    out = []
    for tile in export['tiles']:
        or_, oc = tile['origin']
        th, tw, D = tile['shape']
        data = [[[grid.grad[or_ + lr][oc + lc][k] for k in range(D)]
                 for lc in range(tw)] for lr in range(th)]
        out.append({'origin': (or_, oc), 'shape': (th, tw, D),
                    'gradient': Gradient(data),
                    'gradient_tensor': _tensor((th, tw, D), _flatten(data))})
    return tuple(out)


def connectivity_scores(features=None, pairs=None, *args, **kwargs):
    """Return canonical bottleneck scores/edges for pairs without labels.

    Accepts the same feature/pair layouts as :func:`connectivity_loss`.
    Returns a :class:`LossResult` with ``loss=None`` and no gradient
    accumulation.
    """
    grids, queries_by_grid, _, export = _resolve_problem(
        features, None, pairs, args, kwargs, require_labels=False)
    scores, edges, pairs_flat = [], [], []
    for b, grid in enumerate(grids):
        flat_pairs = [(grid.pixel_id(r1, c1), grid.pixel_id(r2, c2))
                      for (r1, c1), (r2, c2) in queries_by_grid[b]]
        connections = bottleneck_connections(grid, flat_pairs)
        for query, conn in zip(queries_by_grid[b], connections):
            scores.append(conn.score)
            edges.append(conn.edge)
            pairs_flat.append((b, query[0], query[1]))
    return LossResult(
        loss=None, scores=scores, labels=(), pairs=pairs_flat,
        selected_edges=edges, grad=None, grad_tensor=None, grad_nested=None,
        per_image=(), tile_gradients=None, term_count=len(scores),
        reduction='none', export=export)


def connectivity_loss_and_grad(features, pairs, labels, **kwargs):
    """Convenience ``(loss, canonical_gradient)`` tuple entry point."""
    result = connectivity_loss(features, labels, pairs, **kwargs)
    return result.loss, result.grad


class ConnectivityLoss:
    """Configurable callable criterion (torch-criterion style)."""

    def __init__(self, *, reduction='mean', channels_first=False,
                 image_shape=None, block_layout='grid_block'):
        self.reduction = reduction
        self.channels_first = channels_first
        self.image_shape = image_shape
        self.block_layout = block_layout

    def __call__(self, features=None, labels=None, pairs=None, *args, **kwargs):
        kwargs.setdefault('reduction', self.reduction)
        kwargs.setdefault('channels_first', self.channels_first)
        if self.image_shape is not None:
            kwargs.setdefault('image_shape', self.image_shape)
        kwargs.setdefault('block_layout', self.block_layout)
        return connectivity_loss(features, labels, pairs, *args, **kwargs)

    def forward(self, features=None, labels=None, pairs=None, *args, **kwargs):
        return self(features, labels, pairs, *args, **kwargs)


# Name aliases for the most likely entry-point conventions.
bottleneck_connectivity_loss = connectivity_loss
tiled_connectivity_loss = connectivity_loss
compute_connectivity_loss = connectivity_loss
connectedness_loss = connectivity_loss
connectivity_mse_loss = connectivity_loss
widest_path_loss = connectivity_loss
bottleneck_loss = connectivity_loss
compute_bottleneck_connections = bottleneck_connections
widest_path_connections = bottleneck_connections
