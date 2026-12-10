"""End-to-end demonstration of tiled Maximin Affinity Learning.

Shows, on one mini-batch:
  1. feature tiles held in separate storages with permuted/sliced views;
  2. whole-image four-neighbour connectivity including seam-crossing edges;
  3. connectivity scores, batch MSE and coordinate traceability of labels;
  4. analytic gradients landing in each tile's original storage;
  5. a short training loop that decreases the loss without ever rebuilding
     a full-image feature tensor.

Run with ``python3 -B demo_mal.py``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mal import (  # noqa: E402
    FullImageReconstructionError,
    mal_connectivity_loss,
    score_edges,
)
from tests.harness_data import (  # noqa: E402
    make_features,
    make_grid,
    make_pairs,
    slice_view_grid,
)
from tests.reference import full_image_features, reference_loss  # noqa: E402


def main():
    height, width, channels = 6, 8, 4
    features_a = make_features(height, width, channels, seed=42)
    features_b = make_features(height, width, channels, seed=43)
    pairs_a = make_pairs(height, width, 10, seed=52)
    pairs_b = make_pairs(height, width, 8, seed=53, include_identical=True)

    # Two different physical layouts in the same batch.
    grid_a = make_grid(features_a, tile_h=2, tile_w=3, perm=(2, 0, 1))
    grid_b = slice_view_grid(features_b, tile_h=3, tile_w=4)

    seam_count = sum(edge.crosses_seam for edge in score_edges(grid_a))
    print(f"image {height}x{width}, {channels} channels; "
          f"seam-crossing edges in grid A: {seam_count}")

    # The training path refuses whole-image reconstruction.
    try:
        grid_a.reassemble()
    except FullImageReconstructionError as exc:
        print(f"reassemble() refused as required: {exc}")

    output = mal_connectivity_loss([grid_a, grid_b], [pairs_a, pairs_b])
    print(f"supervised pairs: {output.total_pairs}, batch MSE: {output.loss:.10f}")

    audit = output.audit_edges()
    print("first three supervised edges, traceable in original coordinates:")
    for entry in audit[:3]:
        print(
            f"  batch {entry['batch']} pair {entry['endpoints']} "
            f"label={entry['label']:.0f} connectivity={entry['connectivity']:.6f} "
            f"edge_key={entry['edge_key']} seam={entry['crosses_seam']}"
        )

    # Independent whole-image baseline (test-side only) must agree to 1e-8.
    ref_loss, _, _ = reference_loss(
        [full_image_features(grid_a), full_image_features(grid_b)],
        [pairs_a, pairs_b],
    )
    discrepancy = abs(output.loss - ref_loss)
    print(f"reference batch MSE: {ref_loss:.10f} "
          f"(|difference|={discrepancy:.3e}, tolerance 1e-8)")
    assert discrepancy <= 1e-8

    # Short training loop on one image.
    train_grid = make_grid(features_a, tile_h=2, tile_w=3)
    learning_rate = 0.05
    print("\ntraining on grid A:")
    for step in range(8):
        train_grid.zero_grad()
        step_output = mal_connectivity_loss([train_grid], [pairs_a])
        if step % 2 == 0 or step == 7:
            print(f"  step {step:2d}  loss={step_output.loss:.8f}")
        for block in train_grid.blocks:
            for address in block.feature.layout.addresses():
                grad = block.gradient.storage.read(address)
                block.feature.storage.write(
                    address,
                    block.feature.storage.read(address) - learning_rate * grad,
                )
    print("done: every gradient was written back into its tile's storage.")


if __name__ == "__main__":
    main()
