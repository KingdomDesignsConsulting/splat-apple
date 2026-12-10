# Phase 345 corrected streamed training and checkpoint identity

The prepared descriptor selects its training backend. Version three uses the Phase 343 saturated tile-key session and the corrected preview renderer over the Phase 341 packed RGB8 layout. No target repacking is required. Make a separate training descriptor selecting integer version 3 and backend `deterministic-sh0-keyfix-v2`, and pass the SHA-256 of its exact bytes. Leaving the original descriptor and its files accessible preserves resume for existing runs.

| Training input | Descriptor backend | Checkpoint identity | Published preview |
|---|---|---|---|
| Version 1 monolithic or version 2 streamed | `deterministic-sh0-v1` | Raw training descriptor SHA-256 | Version 1, `bounded-sh0-v1` |
| Version 3 streamed | `deterministic-sh0-keyfix-v2` | `deterministic-sh0-keyfix-v2:<raw descriptor sha256>` | Version 2, `bounded-sh0-keyfix-v2` |

The version-three receipt records both `training_descriptor_sha256` and the backend-bound `identity`. Picture bytes, target-index ordering, geometry, the shared 16-frame shard policy, checkpoint file format, source-identity checks, resource limits and receipt-last publication retain their existing contracts. Switching backend starts a separate training run. A checkpoint from another descriptor fails even if that descriptor contains equivalent JSON encoded differently. An explicitly corrected preview of an older ordinary checkpoint remains supported. A checkpoint carrying the corrected training identity requires the corrected preview renderer.

## Execution

Use the qualified Apple Silicon environment and inherited M4 supervisor for physical work. Supply distinct output directories. The following commands illustrate the ordinary public CLI after preparing and authenticating the version-three descriptor.

```sh
python -m mlx_gs.prepared_train_streamed --descriptor "$spec" --descriptor-sha256 "$spec_sha" --prepared "$prepared" --validate-only
python -m mlx_gs.prepared_train_streamed --descriptor "$spec" --descriptor-sha256 "$spec_sha" --prepared "$prepared" --steps 119 --out "$first"
python -m mlx_gs.prepared_train_streamed --descriptor "$spec" --descriptor-sha256 "$spec_sha" --prepared "$prepared" --resume "$first/model.splat" --resume-sha256 "$model_sha" --steps 2 --out "$second"
python -m mlx_gs.preview_checkpoint --descriptor "$second/preview.json" --descriptor-sha256 "$preview_sha" --checkpoint "$second/model.splat" --out "$preview_out"
```

Descriptor validation and negative-resume checks operate on CPU without importing MLX. Compare fresh-process uninterrupted and resumed runs at the same step with a no-spill fixture and a verified spill fixture. Bind each to its actual backend, actual preview output, frozen data and source manifests. Child-run timings should retain training and process/setup elapsed separately. A run of this source tree does not establish installed-wheel behavior.

CPU regression commands:

```sh
python -m unittest discover -s tests -p 'test_prepared_train*.py'
python -m unittest discover -s tests -p 'test_preview*.py'
```
