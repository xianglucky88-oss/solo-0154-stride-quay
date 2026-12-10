"""Maximin connectivity on the four-neighbour graph.

Maximin Affinity Learning scores a pixel pair by the *bottleneck* of the
most reliable path between them: over every path, take the minimum edge
score, then take the maximum of those minima.  On an undirected weighted
graph this value is exactly the weight at which the two vertices become
connected while growing a maximum spanning forest with Kruskal's
algorithm.

Tie rule: edges are processed in descending score order; edges with equal
scores are processed in ascending canonical coordinate-key order.  When an
edge merges two components, every supervised pair split across them gets
this edge as its bottleneck.  The numeric connectivity score remains the
edge's raw inner product -- tie-breaking only decides *which* edge carries
the supervision and hence the gradient.
"""


def _canonical_pair(height, width, a, b):
    """Return endpoint pixel ids ordered by original (row, column)."""
    if a == b:
        return a, b
    ra, ca = divmod(a, width)
    rb, cb = divmod(b, width)
    if (ra, ca) <= (rb, cb):
        return a, b
    return b, a


def kruskal_maximin(edge_keys, scores, height, width, queries):
    """Bottleneck edge for each supervised pixel pair.

    Parameters
    ----------
    edge_keys:
        Canonical coordinate keys of every graph edge, in key order.
    scores:
        Raw edge scores (inner products), parallel to ``edge_keys``.
    queries:
        Iterable of ``(pixel_id_a, pixel_id_b)`` pairs in original-image
        coordinates; order within a pair is normalised here.

    Returns
    -------
    list of ``(edge_index_or_minus_one, score, first_id, second_id)``.
    Pairs of identical pixels use edge index ``-1`` with connectivity score
    ``1.0`` (a pixel is always in its own region); every distinct pair is
    connected because the four-neighbour grid is a connected graph.
    """
    n = height * width
    order = sorted(range(len(edge_keys)), key=lambda i: (-scores[i], edge_keys[i]))

    parent = list(range(n))
    weight = [1] * n  # small-to-large sizes

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # Queries attached to a component while both endpoints are still apart.
    pending = [[] for _ in range(n)]
    results = [None] * len(queries)
    remaining = 0
    for qi, (a, b) in enumerate(queries):
        first, second = _canonical_pair(height, width, int(a), int(b))
        if first == second:
            results[qi] = (-1, 1.0, first, second)
            continue
        pending[first].append(qi)
        pending[second].append(qi)
        remaining += 1

    query_endpoints = [
        _canonical_pair(height, width, int(a), int(b)) for a, b in queries
    ]

    for edge_index in order:
        if remaining == 0:
            break
        key = edge_keys[edge_index]
        row, col, kind = key
        if kind == 0:  # horizontal: (r,c)-(r,c+1)
            u = row * width + col
            v = u + 1
        else:  # vertical: (r,c)-(r+1,c)
            u = row * width + col
            v = u + width
        ru, rv = find(u), find(v)
        if ru == rv:
            continue
        # Small-to-large keeps the pending-query scans near-linear.
        if weight[ru] < weight[rv]:
            ru, rv = rv, ru
        answered_here = []
        for qi in pending[rv]:
            a, b = query_endpoints[qi]
            if (find(a) == ru and find(b) == rv) or (find(b) == ru and find(a) == rv):
                answered_here.append(qi)
        if answered_here:
            answered = set(answered_here)
            # A answered query was waiting on the rv component; it could not
            # simultaneously be pending on ru, so only pending[rv] is pruned.
            pending[rv] = [qi for qi in pending[rv] if qi not in answered]
            for qi in answered:
                results[qi] = (edge_index, scores[edge_index], *query_endpoints[qi])
                remaining -= 1
        parent[rv] = ru
        weight[ru] += weight[rv]
        pending[ru].extend(pending[rv])
        pending[rv].clear()

    for qi, result in enumerate(results):
        if result is None:  # pragma: no cover - grid graphs are connected
            raise RuntimeError(f"query {queries[qi]} never connected; malformed graph")
    return results


def connectivity_table(edge_keys, scored_edges, height, width, queries):
    """Convenience wrapper taking :class:`~mal.edges.ScoredEdge` objects."""
    scores = [edge.score for edge in scored_edges]
    return kruskal_maximin(edge_keys, scores, height, width, queries)
