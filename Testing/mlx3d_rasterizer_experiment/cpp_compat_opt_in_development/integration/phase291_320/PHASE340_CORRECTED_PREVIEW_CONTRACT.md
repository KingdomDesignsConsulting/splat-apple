# Phase 340 opt-in checkpoint preview with saturated depth keys

The Phase 322 native probe verified corrected per-tile membership at the float32 depth boundary. Phase 335 gave the checkpoint viewer a conservative guard that rejects that boundary before the legacy sort. Phase 340 adds a separately named preview descriptor so a caller can choose the corrected planner for an existing authenticated checkpoint. The trainer still uses its existing descriptor, checkpoint identity and planner.

| Preview descriptor | Behavior |
|---|---|
| Version 1, `bounded-sh0-v1` | Existing guarded legacy sort. |
| Version 2, `bounded-sh0-keyfix-v2` | Same projection, footprint, two-million interaction cap, stable sort and compositor. The Phase 322 planner caps the integer depth before packing. |

Select the version and renderer together before hashing the descriptor. The checkpoint bytes, checkpoint SHA-256, training identity and evaluation camera stay common when comparing versions. Both descriptors require the original finite-input, span, coordinate, allocator and artifact checks. The receipt binds the descriptor and checkpoint digests, selected renderer and decoded camera. The preview is forward-only.

## Physical acceptance

Use the two synthetic v2 checkpoints built by `phase340_preview_fixture.py`. They encode actual world parameters and regular camera descriptors with no image assets. Each has a near red Gaussian centered at (24, 8) in tile 1 and a far green Gaussian centered at (8, 8) in tile 0. Each has a two-pixel radius. The independent CPU reference projects the stored state in float64 and composites tile 0 with row 1 and tile 1 with row 0. The camera is 32 × 16; the expected red and green center channels both equal 0.39346934. Require native float32 RGB within 2e-6 absolute of the independent reference.

| Fixture | Depth span | Required outcomes |
|---|---:|---|
| Ordinary | 7 | Both public descriptor versions load the same state. Both render exact-matching float32 frames, PNG bytes and decoded RGB. Both match the ordered reference. |
| Spill | 39 | The v1 CLI rejects before publishing a preview directory. The v2 CLI succeeds, matches the ordered oracle and produces the expected red and green centers. |

Check that the published receipt hashes the actual renderer frame and actual PNG. Validate descriptor version, renderer, identity, camera and checkpoint bindings. Require two interactions in every rendered case. Test CPU rejection of mixed version/renderer pairs and nonfinite depths/spans. Record fresh serial guarded M4 results separately from the previous Phase 322 tile-planner contract. An affected-scene training trajectory, backward accuracy and cross-backend resume require separate qualification.
