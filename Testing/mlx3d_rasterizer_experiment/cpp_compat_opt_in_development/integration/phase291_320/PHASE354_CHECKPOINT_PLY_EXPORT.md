# Authenticated SH0 checkpoint export to PLY

From the source checkout, pass the descriptor SHA-256 from the completed training receipt. The descriptor binds the checkpoint digest and backend identity. The exporter verifies the entire bounded v2 checkpoint on CPU.

```sh
python -m mlx_gs.export_checkpoint_ply \
  --descriptor run/preview.json --descriptor-sha256 "$PREVIEW_DESCRIPTOR_SHA256" \
  --checkpoint run/model.splat --out exported
```

Use a fresh output directory. Completion produces `model.ply` and a final `receipt.json` binding the PLY size and hash to the step, population, descriptor and checkpoint. A run interrupted before its receipt can be retried at a fresh path.

The PLY uses the same 17 binary little-endian float32 vertex properties as the existing SH0 exporter. Positions, log-scales, wxyz quaternion components, opacity logits and SH0 coefficients retain their exact stored bits and row order. Normals are positive zero. The export uses the checkpoint's coordinate system. The PLY contains appearance and geometry, while resumable optimizer, sampler and lineage state stays in `model.splat`. Viewers interpret raw opacity logits at display time according to their own implementation.

## CPU verification

Six host tests passed. They cover signed-zero and field order, exact repeated bytes, legacy and corrected identities, malformed checkpoint bounds, digest checks, existing output and directory sync error handling. A separate literal CLI audit used three fresh processes for each workload and read the complete little-endian payload with an independent parser.

| Workload | Vertices | Payload bytes | Median complete process | Median independent parse and comparison |
| --- | ---: | ---: | ---: | ---: |
| Retained Phase 345 corrected checkpoint | 4,096 | 278,528 | 59.0 ms | 5.6 ms |
| Synthetic codec limit | 100,000 | 6,800,000 | 87.3 ms | 130.3 ms |

The process times include Python startup, authentication, serialization and local durable writes. All repeated exports for each workload had the same exact PLY SHA-256. No dataset images or GPU were used. The measured compatibility is the interchange format and exact parameter values.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
python -m unittest discover -s tests -p test_export_checkpoint_ply.py
python "$d/audit_phase354_checkpoint_ply.py" \
  --phase345-origin "$PHASE345_RESUMED_DIRECTORY" \
  --out results/phase354-ply-audit-new.json
```

[Readback](phase354_export_ply_readback.json)
