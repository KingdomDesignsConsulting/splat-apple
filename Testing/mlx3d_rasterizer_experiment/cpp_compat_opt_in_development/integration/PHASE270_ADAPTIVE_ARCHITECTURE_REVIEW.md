# Phase 270 adaptive architecture review

Keep the Phase 260 source and frozen objective as the reference for practical SH0 training. The Phase 266 alternative cadences failed to improve Bonsai consistently. Phase 267 showed first-event parent divergence in both cache replays, reinforcing the decision against selecting the combined cache path. Use qualified SH0 training as a reference for controlled SH1 development comparisons.

The scope expanded in two separate ways. The degree-one adapter passed independent view-direction, coefficient and population checks, while the existing SH0 codec rejects its extra tensors. SH0 training completed and recovered at 25,000 initial Gaussians in two synthetic runs. Extending SH1 checkpointing, testing reduced real-scene quality, and probing 50,000 recoverable SH0 points are the next independent priorities. An SH1 quality benefit has not been established.

Defer SH2, SH3, a direct native rewrite, and mixed precision until an integrated appearance or scaling limitation is measured. No new population default is selected. The biggest useful quality question is whether SH1 improves the development scenes at matched initialization without undermining recovery and wall-clock time.

[Cadence](PHASE266_BONSAI_EDIT_CADENCE.md) · [Attribution](PHASE267_CACHE_POPULATION_ATTRIBUTION.md) · [SH1 contract](PHASE268_SH1_APPEARANCE_CONTRACT.md) · [Recoverable scale](PHASE269_RECOVERABLE_SCALE.md)
