"""Fault-injection demonstration.

Three independent defects are injected into copies of the production code
paths.  The layered acceptance checks must attribute each defect to the
earliest stage at which it is observable:

  * a corrupted seam score      -> L0 (seam)
  * a corrupted connectivity    -> L1/L2 (whole-image connectivity)
  * a corrupted gradient return -> L3 (block update), with L0-L2 still green

Run with ``python3 -B tests/fault_injection.py``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mal import loss  # noqa: E402
from mal.blocks import FeatureBlock  # noqa: E402
from mal.edges import ScoredEdge  # noqa: E402
from mal.geometry import all_edge_keys, edge_endpoints  # noqa: E402
from mal.maximin import kruskal_maximin  # noqa: E402
from tests.harness_data import make_features, make_grid, make_pairs  # noqa: E402
from tests.reference import reference_loss  # noqa: E402

# Bindings actually used by the loss module.
_LOSS_SCORE_EDGES = loss.score_edges
_LOSS_KRUSKAL = loss.kruskal_maximin
_ORIGINAL_ADD_GRAD = FeatureBlock.add_feature_grad


def _direct_score_edges(grid):
    """Independent copy of edge scoring, used to build corrupted variants."""
    out = []
    for key in all_edge_keys(grid.height, grid.width):
        (r0, c0), (r1, c1) = edge_endpoints(grid.height, grid.width, key)
        b0, b1 = grid.owner(r0, c0), grid.owner(r1, c1)
        if b0 is not b1:
            v0 = b0.seam_view(r0, c0).values()
            v1 = b1.seam_view(r1, c1).values()
            value = sum(a * b for a, b in zip(v0, v1))
        else:
            value = sum(
                b0.feature_at(r0, c0, k) * b0.feature_at(r1, c1, k)
                for k in range(grid.channels)
            )
        out.append(ScoredEdge(key, ((r0, c0), (r1, c1)), value, b0 is not b1))
    return out


def seam_corrupted_scores(grid):
    return [
        ScoredEdge(
            edge.key, edge.endpoints,
            edge.score + 0.37 if edge.crosses_seam else edge.score,
            edge.crosses_seam,
        )
        for edge in _direct_score_edges(grid)
    ]


def connectivity_corrupted(edge_keys, scores, height, width, queries):
    answers = kruskal_maximin(edge_keys, scores, height, width, queries)
    out, flipped = [], False
    for edge_index, score, first, second in answers:
        if not flipped and edge_index != -1:
            out.append((edge_index, score + 0.21, first, second))
            flipped = True
        else:
            out.append((edge_index, score, first, second))
    return out


def install_gradient_corruption():
    def add_feature_grad(self, row, col, channel, value):
        # Drop 30% of every returned gradient; forward outputs stay exact.
        return _ORIGINAL_ADD_GRAD(self, row, col, channel, value * 0.7)

    FeatureBlock.add_feature_grad = add_feature_grad


def _collect_tiled_grads(grid):
    tiled_grad = {}
    for row in range(grid.height):
        for col in range(grid.width):
            block = grid.owner(row, col)
            for channel in range(grid.channels):
                selector = block._physical_selector(
                    row - block.spec.row0, col - block.spec.col0, channel
                )
                value = block.gradient.storage.read(
                    block.gradient.layout.address(selector)
                )
                if value != 0.0:
                    tiled_grad[(row, col, channel)] = value
    return tiled_grad


def run_case(features, pairs, *, patched_scorer=None, patched_kruskal=None,
             gradient_patch=False):
    loss.score_edges = patched_scorer or _LOSS_SCORE_EDGES
    loss.kruskal_maximin = patched_kruskal or _LOSS_KRUSKAL
    if gradient_patch:
        install_gradient_corruption()
    try:
        grid = make_grid(features, tile_h=2, tile_w=3)
        output = loss.mal_connectivity_loss([grid], [pairs])
        ref_loss, _, ref_grad = reference_loss([features], [pairs])
        tiled_grad = _collect_tiled_grads(grid)
    finally:
        loss.score_edges = _LOSS_SCORE_EDGES
        loss.kruskal_maximin = _LOSS_KRUSKAL
        FeatureBlock.add_feature_grad = _ORIGINAL_ADD_GRAD
    return output, ref_loss, ref_grad[0], tiled_grad


def report(name, output, ref_loss, ref_grad, tiled_grad, *, expect_layer):
    forward_ok = abs(output.loss - ref_loss) <= 1e-8
    grad_ok = set(ref_grad) == set(tiled_grad) and all(
        abs(tiled_grad[k] - v) <= 1e-8 for k, v in ref_grad.items()
    )
    print(f"\n=== {name} (expected earliest visible layer: {expect_layer}) ===")
    print(f"  L0-L2 forward/loss identical to reference: {forward_ok}")
    print(f"  L3 per-pixel gradients identical:          {grad_ok}")
    return forward_ok, grad_ok


def main():
    h, w, c = 6, 8, 4
    features = make_features(h, w, c, seed=901)
    pairs = make_pairs(h, w, 16, seed=911)
    results = []

    out, ref_loss, ref_grad, tiled = run_case(
        features, pairs, patched_scorer=seam_corrupted_scores
    )
    forward_ok, _ = report(
        "seam score corruption", out, ref_loss, ref_grad, tiled,
        expect_layer="L0 seam",
    )
    results.append(("seam", not forward_ok))

    out, ref_loss, ref_grad, tiled = run_case(
        features, pairs, patched_kruskal=connectivity_corrupted
    )
    forward_ok, _ = report(
        "maximin connectivity corruption", out, ref_loss, ref_grad, tiled,
        expect_layer="L1/L2 connectivity",
    )
    results.append(("connectivity", not forward_ok))

    out, ref_loss, ref_grad, tiled = run_case(
        features, pairs, gradient_patch=True
    )
    forward_ok, grad_ok = report(
        "block gradient write-back corruption", out, ref_loss, ref_grad, tiled,
        expect_layer="L3 block update",
    )
    results.append(("gradient", forward_ok and not grad_ok))

    print("\nLocalisation summary:")
    all_good = True
    for defect, detected_at_expected_layer in results:
        status = "PASS" if detected_at_expected_layer else "FAULT NOT ISOLATED"
        all_good &= detected_at_expected_layer
        print(f"  [{status}] {defect} defect surfaced at its expected layer")
    if not all_good:
        sys.exit(1)


if __name__ == "__main__":
    main()
