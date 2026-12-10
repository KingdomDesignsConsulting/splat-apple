# Opt-in directional world-mean training

An authenticated streamed version-four descriptor selects the experimental backend `deterministic-sh0-directional-mean-v3`. It uses the current prepared RGB8 shard layout, SH0 inputs, and v2 checkpoint format. To create it from normalized training-only inputs, select the backend explicitly when packing.

```sh
python -m mlx_gs.pack_prepared_streamed \
  --source-dir "$SOURCE_DIR" --source-manifest "$SOURCE_MANIFEST" \
  --source-manifest-sha256 "$SOURCE_MANIFEST_SHA256" \
  --backend deterministic-sh0-directional-mean-v3 --out "$PACKED"
```

Use the packed descriptor and its exact SHA-256 with the existing streamed training CLI. A v4 checkpoint identity has the form `deterministic-sh0-directional-mean-v3:<descriptor-sha256>`. Authenticate every continuation against the same descriptor and checkpoint digest. Mixed v3 and v4 resume attempts fail before training even when the prepared storage and sampler match. The published preview remains version 2, `bounded-sh0-keyfix-v2`. It authenticates either corrected training identity and rejects a downgrade to the v1 preview renderer. The original packer default still emits v2.

The optional runtime computes the directional mean derivative only for rows that meet the qualified Phase 362 selection rule in an affected frame. The corrected forward projection, depth keys, tile order, alpha branches, loss and non-position VJPs follow the existing corrected route. A frame with no eligible positions uses the normal corrected differentiation path. An activated frame calculates the complete original world-position VJP first and then selects the directional value for eligible rows. This final selection preserves bypass bytes and avoids summing a gradient delta into unchanged zero components. The checkpoint policy, population edit clock, optimizer, sampler and publication code remain in the shared implementation.

The CPU contract tests cover exact v4 pairing, literal validation without MLX, descriptor and checkpoint identity binding, cross-backend resume refusals, preview downgrade rejection, unchanged legacy dispatch, and the explicit packer backend. Native qualification requires exact ordinary v3/v4 images and gradients, unchanged non-position and nonselected gradients on the affected fixture, evidence of an active directional update, and bitwise v4 continuation through a scheduled nonempty edit in separately admitted processes. A separate guarded runner will provide those checks and preserve all numerical misses.

Phase 368 qualified the directional mean calculation against the fixed-native-forward reference for both frozen Kitchen and Room witnesses. Its Kitchen signed comparison against the fully FP64 world-projected image derivative still missed the tolerance. This scoped training backend keeps that forward geometry and does not claim to correct its numerical discrepancy.
