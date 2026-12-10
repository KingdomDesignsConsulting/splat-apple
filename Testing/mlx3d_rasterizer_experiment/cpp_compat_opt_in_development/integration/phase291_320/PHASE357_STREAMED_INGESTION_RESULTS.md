# Phase 357 portable streamed ingestion audit

The ordinary CPU packer reproduced the authenticated Phase 341 Kitchen store at 640 × 480 from caller-authored RGB8 inputs. The parent receipt and source descriptor matched their recorded SHA-256 values. The audit unpacked only the existing authenticated training shards and checked each frame against its original ordered digest before providing it to the packer. The preparation read no source photos or held-out images.

| Check | Observed result |
| --- | --- |
| Training targets | All 255 ordered frames matched, totaling 235,008,000 bytes |
| Store | Exact manifest, target index, and all 16 raw shards |
| Geometry | Exact NPZ bytes and all seven decoded arrays, including the 255 camera poses and intrinsics |
| Initialization | 4,096 Gaussians with exact prepared parameters |
| Sampler | Exact original 255-index order |
| Corrected descriptor | Exact Phase 345 v3 descriptor bytes and backend-bound checkpoint identity |
| Public validation | The existing corrected checkpoint authenticated at step 119 with all 255 targets verified |

The audit ran both commands in fresh CPU processes. It used the existing Phase 345 checkpoint as a read-only validation input. This proves input interoperability for the measured fixture and checkpoint. No training updates or native timing comparisons were performed.

[Source-safe readback and digests](phase357_streamed_ingestion_readback.json)

## Reproduce

Use the pinned Phase 341 receipt and prepared store, the retained Phase 345 step-119 checkpoint, and the packer source hash in the readback. The script writes a fresh private packed store and source manifest, removes transient unpacked RGB inputs after packaging, and writes a source-safe report.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
python "$d/audit_phase357_streamed_ingestion.py" \
  --phase341-fixture "$PHASE341_FIXTURE" \
  --phase345-checkpoint "$PHASE345_CHECKPOINT" \
  --private-dir "$NEW_PRIVATE_RESULT_DIR" \
  --out "$NEW_READBACK_JSON"
```
