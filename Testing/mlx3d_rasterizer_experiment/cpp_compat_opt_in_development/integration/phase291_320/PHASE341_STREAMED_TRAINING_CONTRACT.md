# Phase 341 streamed prepared training

The opt-in entry point `python -m mlx_gs.prepared_train_streamed` consumes a version-two prepared training descriptor. Its geometry, normalization, sampler, trainer, checkpoint, and output publication use the existing deterministic SH0 workflow. Streaming changes how verified CPU target bytes reach that workflow. Version-one descriptors continue to use `mlx_gs.prepared_train` and its 64 MiB bundle limit.

## Input format

The training descriptor has the same keys and validation rules as version one, with integer `version` equal to 2. Its `prepared_sha256` identifies the exact storage manifest bytes. The SHA-256 of the *training descriptor bytes* is the checkpoint identity. Preserve those bytes through restarts. Modifying whitespace, view order, sampler, seed, dimensions, protocol, geometry or any target changes at least one identity in the chain. This format supports up to 255 training views and dimensions up to 1024 per side, under the existing trainer and preview bounds.

| Prepared directory member | Layout |
|---|---|
| `manifest.json` | UTF-8 object with exactly `version` (integer 1), `format` (`rgb8-packed16-v1`), `geometry_sha256` and `target_index_sha256`. Both digests are lowercase 64-character hex SHA-256. |
| `geometry.npz` | At most 64 MiB. Stored, uncompressed NPY v1.0 C-order arrays containing the original five SH0 fields, W2C and intrinsics. Population 128–6,144. The fields and W2C are little-endian float32, intrinsics are little-endian float64. Camera rows follow descriptor view order. |
| `target-index.bin` | Exactly one raw 32-byte SHA-256 digest per view, in descriptor view order. Hash the C-order 8-bit RGB payload after preparation at the declared width and height. |
| `targets-000.rgb`, `targets-001.rgb`, … | Concatenated raw uint8 H×W×3 RGB frames, 16 per shard. The last shard contains exactly the remaining frames. No headers, padding, compression or filenames derived from view IDs. |

For view index $i$, the shard number is $\lfloor i/16\rfloor$ and the offset in bytes is $(i\bmod16)\,3WH$. The reader pins one directory file descriptor and opens its required members by fixed names. Opening checks the bounded size and regular-file type of every shard. Reads of target frames recheck file type and length, hash the bytes just read against the index, and expose the resulting immutable frame to the trainer. A replaced or corrupted frame fails before its corresponding training update. A failed training call cannot publish a successful model receipt. Output commit semantics are inherited from the version-one publisher. A full read of every target can be requested before training.

## Commands

Use the training descriptor path, its exact digest, and the prepared directory path. Validate-only runs on CPU and reads every frame. Normal training reads and authenticates each scheduled frame when consumed. The success receipt records which mode occurred.

```sh
python -m mlx_gs.prepared_train_streamed --descriptor "$spec" --descriptor-sha256 "$spec_sha" --prepared "$prepared" --validate-only
python -m mlx_gs.prepared_train_streamed --descriptor "$spec" --descriptor-sha256 "$spec_sha" --prepared "$prepared" --steps 1 --out "$first_out"
python -m mlx_gs.prepared_train_streamed --descriptor "$spec" --descriptor-sha256 "$spec_sha" --prepared "$prepared" --steps 1 --resume "$first_out/model.splat" --resume-sha256 "$model_sha" --out "$second_out"
```

Use the established single-worker GPU supervisor for physical campaign runs. Supply new output directories and keep checkpoints, source images and target shards local. Prepare shards in an unpublished staging location, durably finish and verify each member, and publish the descriptor or receipt last so readers cannot mistake a partial write for a complete dataset.

## Target storage and logical I/O

| 255 views | At 640×480 | At 1024×768 |
|---|---:|---:|
| All RGB8 target payloads | 224.121 MiB | 573.750 MiB |
| Full 16-frame shard | 14.063 MiB | 36.000 MiB |
| A single RGB8 view | 0.879 MiB | 2.250 MiB |
| Single view, RGB8 plus two CPU float32 arrays during the inherited conversion | 7.910 MiB | 20.250 MiB |
| 600 scheduled frame reads | 527.344 MiB | 1,350.000 MiB |

Each case has 16 shard files and an 8,160-byte digest index. Each full validation scan adds one read of the complete RGB8 payload. The table counts logical application reads. It excludes filesystem caching, OS read-ahead, model and camera memory, rendering and gradients, and transfers into MLX. Actual Metal execution capacity depends on the scene and existing interaction and allocator guards.

CPU tests from the experiment checkout:

```sh
python -m unittest discover -s tests -p 'test_prepared_train*.py'
```

These cover exact sampled target bytes and float32 values, full CPU validation with MLX imports forbidden, partial final shards, file replacement and corruption, missing and symlinked shards, archive layouts, invalid cameras, checkpoint identity and failure before publication. Physical high-resolution training and quality require their own receipts.
