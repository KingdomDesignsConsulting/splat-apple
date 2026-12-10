# Phase 358 portable Room workflow reliability

The primary Phase 326 Room map registered 251 of the 255 frozen training cameras. The earlier Phase 327 evaluation retains its full 255-camera gate and stays unrun. Phase 358 measures the prepared workflow on those 251 existing registered roles. It inherits the Phase 325 split and Phase 326 map and staging hashes. It excludes the four missing training roles and the 15 development and 41 final roles. The preparation uses zero held-out images, transferred poses or new mapping.

## Frozen CPU inputs

The preparer reads only the 251 registered JPEGs from the previously staged training directory. It authenticates each file against the Phase 326 staged manifest and decodes those same verified bytes. It preserves the full 3:2 field at 384 × 256 using Pillow LANCZOS. The seven NumPy arrays use the genuine fitted PINHOLE geometry and normalize by mean registered camera center and maximum camera radius. The original photo coordinates use COLMAP's corner convention. Resize intrinsics and subtract half a pixel once for the integer-center raster. The 4,096 starting landmarks are a frozen seeded draw of eligible train-map points. Sampler indices use a seed-20402 permutation of the filename-ordered registered cohort. The protocol records all four omitted names.

The ordinary packer wrote the corrected v3 descriptor and 16 RGB8 shards totaling 74,022,912 bytes. Native source size was 1557 × 1038, and the original model contains 44,676 points with valid backlinks and at least two distinct training cameras per track. The preparation independently checked every packed target digest and the ordinary CPU training CLI verified all 251 views. The frozen initial projection measured at most 514,164 padded interactions, leaving 1,485,836 against the unchanged 2,000,000 runtime cap. This estimate covers initial states.

[CPU readback and provenance](phase358_room_cpu_readback.json)

## Physical acceptance

Reuse the exclusive shared GPU supervisor, 15% two-reading admission, runtime guards, and pinned cached offline dependencies. Use four fresh public processes: a 121-step reference, a 119-step prefix, a separate two-step resume, and an external corrected preview. Require a nonempty population edit at step 120, an identical sampler slice and event, and exact authenticated model bytes and all 19 tensors at step 121. Compare training preview descriptor and float32 frame hashes. The external preview must authenticate the same model and corrected renderer and produce the matching frame hash and a verifiable decoded RGB PNG at the nominated training camera. Record child duration and process RSS; they are diagnostics for this workload. The held-out quality question remains outside the measured workflow.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
python "$d/prepare_phase358_room_reliability.py" \
  --phase326-run "$PHASE326_PRIVATE_ROOM_RUN" \
  --private-dir "$NEW_PRIVATE_ROOM_BUNDLE" --out "$NEW_CPU_READBACK"
export ROOM_PHASE358_PREPARED="$NEW_PRIVATE_ROOM_BUNDLE"
python "$d/run_phase358_room_reliability.py" --attest-m4 --out "$NEW_PHYSICAL_REPORT"
```
