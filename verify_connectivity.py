#!/usr/bin/env python3
"""Standalone acceptance check for the bottleneck connectivity loss.

Runs the spec's core guarantees without pytest:
  * hand-computed bottleneck / MSE / gradient routing;
  * coordinate tie-break determinism;
  * tile partitions and tensor-view layouts agreeing with the whole image;
  * analytic gradients matching central finite differences;
  * root-level import shims and the stridequay public API.

Run:  python3 -B verify_connectivity.py
"""

import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stridequay import connectivity_loss, connectivity_scores, tensor, select, permute, reshape, materialize
import connectivity_loss as root_api  # noqa: E402


def close(a, b, tol=1e-9):
    return math.isclose(a, b, rel_tol=0, abs_tol=tol)


def main():
    # 1) Hand-computed 2x2 D=1 case.
    features = [[[1.0], [2.0]], [[3.0], [4.0]]]
    pairs = [((0, 0), (1, 1)), ((0, 1), (1, 0))]
    labels = [1.0, 0.0]
    r = connectivity_loss(features, pairs=pairs, labels=labels)
    assert close(r.loss, 34.0, 1e-12), r.loss
    assert r.scores == (3.0, 8.0), r.scores
    assert r.selected_edges[0].key == ((0, 0), (1, 0))
    assert r.selected_edges[1].key == ((0, 1), (1, 1))
    g = r.grad
    assert close(g.at(0, 0, 0), 6.0) and close(g.at(1, 0, 0), 2.0)
    assert close(g.at(0, 1, 0), 32.0) and close(g.at(1, 1, 0), 16.0)
    assert root_api.connectivity_loss is connectivity_loss

    # 2) Tie-break: all scores equal -> coordinate key order decides; the
    #    engine must agree with a direct Kruskal sort expectation (unique).
    tie = connectivity_loss([[[1.0]], [[1.0]], [[1.0]]],
                            pairs=[((0, 0), (2, 0))], labels=[1.0])
    assert tie.scores[0] == 1.0
    # Path 0-1-2; both edges score 1; the selected bottleneck is the later
    # key edge ((1,0),(2,0)) under descending Kruskal merge semantics.
    assert tie.selected_edges[0].key == ((1, 0), (2, 0)), tie.selected_edges[0].key

    # 3) Tile / layout invariance on a random 4x6x3 tensor.
    rng = random.Random(20261209)
    H, W, D = 4, 6, 3
    flat = [rng.uniform(-1, 1) for _ in range(H * W * D)]
    F = tensor((H, W, D), flat)
    P = [((0, 0), (3, 5)), ((0, 5), (3, 0)), ((1, 2), (2, 3)),
         ((0, 1), (3, 4)), ((2, 0), (1, 5)), ((0, 3), (3, 2))]
    Y = [1, 0, 1, 0, 0, 1]
    full = connectivity_loss(F, pairs=P, labels=Y)

    def assert_same(res, name):
        assert close(res.loss, full.loss, 1e-12), (name, res.loss, full.loss)
        assert all(close(a, b, 1e-12) for a, b in zip(res.scores, full.scores)), name
        assert [e.key for e in res.selected_edges] == [e.key for e in full.selected_edges], name
        for rr in range(H):
            for cc in range(W):
                for k in range(D):
                    assert close(res.grad.at(rr, cc, k), full.grad.at(rr, cc, k), 1e-9), \
                        (name, rr, cc, k)

    for th, tw in ((2, 2), (1, 3), (4, 2), (2, 3)):
        tiles, origins = [], []
        for r0 in range(0, H, th):
            for c0 in range(0, W, tw):
                view = select(F, slice(r0, min(r0 + th, H)),
                              slice(c0, min(c0 + tw, W)), slice(None))
                tiles.append(materialize(view) if (th, tw) != (2, 2) else view)
                origins.append((r0, c0))
        assert_same(connectivity_loss(tiles, origins=origins, pairs=P, labels=Y),
                    f'tiles {th}x{tw}')

    chw = permute(F, (2, 0, 1))
    assert_same(connectivity_loss(chw, channels_first=True, pairs=P, labels=Y), 'chw view')
    flat_view = reshape(F, (H * W, D))
    assert_same(connectivity_loss(flat_view, image_shape=(H, W), pairs=P, labels=Y),
                'flat view')

    # 4) Finite-difference gradient check on nested features.
    rng = random.Random(11)
    H2, W2, D2 = 3, 3, 2
    feat = [[[rng.uniform(-1, 1) for _ in range(D2)] for _ in range(W2)] for _ in range(H2)]
    P2 = [((0, 0), (2, 2)), ((0, 2), (2, 0)), ((1, 0), (1, 2)), ((0, 1), (2, 1))]
    Y2 = [1, 0, 1, 0]
    base = connectivity_loss(feat, pairs=P2, labels=Y2)
    eps = 1e-6
    for rr in range(H2):
        for cc in range(W2):
            for k in range(D2):
                plus = [row[:] for row in feat]
                plus[rr] = [vec[:] for vec in plus[rr]]
                plus[rr][cc] = list(plus[rr][cc])
                plus[rr][cc][k] += eps
                minus = [row[:] for row in feat]
                minus[rr] = [vec[:] for vec in minus[rr]]
                minus[rr][cc] = list(minus[rr][cc])
                minus[rr][cc][k] -= eps
                fd = (connectivity_loss(plus, pairs=P2, labels=Y2).loss
                      - connectivity_loss(minus, pairs=P2, labels=Y2).loss) / (2 * eps)
                assert close(fd, base.grad.at(rr, cc, k), 1e-4), \
                    (rr, cc, k, base.grad.at(rr, cc, k), fd)

    # 5) Scores-only entry point.
    scores = connectivity_scores(F, P)
    assert list(scores.scores) == list(full.scores)

    print('VERIFY CONNECTIVITY: ALL CHECKS PASSED')
    print(f'  hand-case loss={r.loss:.6f}  whole loss={full.loss:.6f}  '
          f'terms={full.term_count}')


if __name__ == '__main__':
    main()
