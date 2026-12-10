# Recover an interrupted corrected streamed run

Use this procedure for either opt-in corrected streamed backend. Keep the profile from the original prepared descriptor.

| Training descriptor version | Backend and checkpoint identity prefix |
| --- | --- |
| 3 | `deterministic-sh0-keyfix-v2` |
| 4 | `deterministic-sh0-directional-mean-v3` |

The checkpoint identity is the backend name followed by a colon and the exact training descriptor SHA-256.

## Identify the completed segment

1. Keep the original `descriptor.json` and `prepared/` store together. Obtain the exact training descriptor SHA-256 from the trusted preparation receipt, such as `packed-run/receipt.json` from the streamed packer.
2. In the output of a known run, find `receipt.json` alongside `model.splat` and `preview.json`. The training receipt is the completion marker. Check for `status: "PASS"`, `mode: "training"`, the original version and backend, and the original `training_descriptor_sha256`. Use the receipt from your trusted execution or compare it with an independently recorded receipt digest. The preparation and completed-run receipts supply the required hashes without separate run notes.
3. Leave any output directory without its completion marker in place. For a retry, use the last verified completed segment and a fresh output directory. If several known segments are available, validate each against the same prepared inputs and use the highest authenticated absolute step on the intended branch. Two different checkpoints at the same highest step require a branch choice.

## Authenticate on CPU

In the example, `PACKED_DIR` is the original prepared bundle root and `SEGMENT_DIR` is the completed training output. Set `TRAIN_DESCRIPTOR_SHA256` from the preparation receipt. Set `CHECKPOINT_SHA256` and `PREVIEW_DESCRIPTOR_SHA256` from `checkpoint_sha256` and `preview_descriptor_sha256` in the completed training receipt.

```sh
python -m mlx_gs.prepared_train_streamed \
  --descriptor "$PACKED_DIR/descriptor.json" --descriptor-sha256 "$TRAIN_DESCRIPTOR_SHA256" \
  --prepared "$PACKED_DIR/prepared" \
  --resume "$SEGMENT_DIR/model.splat" --resume-sha256 "$CHECKPOINT_SHA256" --validate-only

python -m mlx_gs.preview_checkpoint \
  --descriptor "$SEGMENT_DIR/preview.json" --descriptor-sha256 "$PREVIEW_DESCRIPTOR_SHA256" \
  --checkpoint "$SEGMENT_DIR/model.splat" --validate-only
```

Require both commands to pass. The streamed validation authenticates all prepared targets and the checkpoint under the original training identity. Its `start_step` and the preview validator's `step` must equal the completed receipt's `step`. Confirm that the preview validator reports the same checkpoint hash and identity. A marker can be present even when a killed producer never printed its final receipt. Use these file and digest checks before continuing.

## Resume or use the endpoint

Choose a positive `ADDITIONAL_STEPS` such that the authenticated step plus the requested steps is at most 600. Set `NEW_OUT` to a new directory path.

```sh
python -m mlx_gs.prepared_train_streamed \
  --descriptor "$PACKED_DIR/descriptor.json" --descriptor-sha256 "$TRAIN_DESCRIPTOR_SHA256" \
  --prepared "$PACKED_DIR/prepared" \
  --resume "$SEGMENT_DIR/model.splat" --resume-sha256 "$CHECKPOINT_SHA256" \
  --steps "$ADDITIONAL_STEPS" --out "$NEW_OUT"
```

Step 600 is the training endpoint. Keep its completed artifacts for preview or [PLY export](PHASE354_CHECKPOINT_PLY_EXPORT.md). The validated workflow rejects an additional update at that step before native training and leaves the requested output path absent.

[Process-death verification](PHASE348_PUBLICATION_FAULT_RESULTS.md) · [Version-3 full-budget verification](PHASE353_FULL_BUDGET_RESTART_RESULTS.md) · [Version-4 full-budget verification](PHASE376_DIRECTIONAL_FULL_BUDGET_RESULTS.md)
