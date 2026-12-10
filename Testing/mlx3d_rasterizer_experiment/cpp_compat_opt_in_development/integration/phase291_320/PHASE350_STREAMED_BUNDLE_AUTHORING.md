# Author a prepared streamed SH0 training bundle

`mlx_gs.pack_prepared_streamed` creates a training descriptor and an authenticated RGB8 store on CPU. Supply normalized SH0 geometry, camera rows and already resized training images. The command authenticates the manifest, geometry and source bytes, checks every camera, and independently reopens each packed target using the streamed trainer's reader.

## Source manifest

Save UTF-8 JSON with these fields. Replace the example digest strings with the lowercase SHA-256 values of the exact input files and provenance.

```json
{
  "version": 1,
  "size": [640, 480],
  "seed": 20402,
  "protocol_sha256": "<protocol SHA-256>",
  "sampler_order": [0],
  "geometry": {"file": "geometry.npz", "sha256": "<geometry SHA-256>"},
  "views": [
    {"id": "train-0000", "role": "train", "file": "view-0.rgb", "encoding": "rgb8", "sha256": "<image SHA-256>"}
  ]
}
```

Put the geometry and images directly in the supplied source directory. The view order sets the geometry camera row and target index. The sampler must be a permutation of those indices. Record your training-only data provenance separately and use its digest as `protocol_sha256`. The manifest authenticates the supplied roles and digest.

The geometry archive is a stored NumPy NPZ containing seven C-contiguous arrays:

| Member | Dtype | Shape |
| --- | --- | --- |
| `means` | little-endian float32 | `N×3` normalized world coordinates |
| `scales` | little-endian float32 | `N×3` log scales |
| `quaternions` | little-endian float32 | `N×4` in wxyz order |
| `opacities` | little-endian float32 | `N×1` logits |
| `sh_coeffs` | little-endian float32 | `N×1×3` SH0 coefficients |
| `W2C` | little-endian float32 | `V×4×4` normalized world-to-camera poses |
| `intrinsics` | little-endian float64 | `V×4` in fx, fy, cx, cy order at integer pixel centers |

`rgb8` sources are row-major `H×W×3` RGB bytes. `png` and `jpeg` sources require Pillow and must be single-frame RGB at the exact target size in their stored orientation. The command records the decoder version for encoded inputs. Camera solving, image resizing and scene normalization happen before packaging. The streamed trainer's limits apply, including up to 255 views, 1,024 pixels per side, 128–6,144 points and sixteen views per shard.

## Pack and validate

```sh
python -m mlx_gs.pack_prepared_streamed \
  --source-dir source-images --source-manifest source.json \
  --source-manifest-sha256 "$SOURCE_SHA" --out packed-run

python -m mlx_gs.prepared_train_streamed \
  --descriptor packed-run/descriptor.json --descriptor-sha256 "$DESCRIPTOR_SHA" \
  --prepared packed-run/prepared --validate-only
```

Take `DESCRIPTOR_SHA` from the completed `packed-run/receipt.json`. The default selects descriptor v2 with `deterministic-sh0-v1`. Add `--backend deterministic-sh0-keyfix-v2` to produce a v3 descriptor with the corrected training checkpoint identity. Repacking the same source inputs with a different backend keeps the target store bytes and changes the descriptor and checkpoint identity.

Choose a new output directory outside the input directory. The command stages and verifies `descriptor.json` and `prepared/` before publishing those members and links `receipt.json` last. After an interruption, a surviving output path without its receipt is incomplete. Use a new output directory for the retry.

## CPU verification

```sh
python -m unittest discover -s tests -p 'test_pack_prepared_streamed.py'
```

The test suite exercises literal pack and validation commands, a byte-identical repack, the two backend identities, exact source bytes for all three input encodings, and a 69 MiB raw store with a 24 MiB Python-allocation ceiling. It also verifies malformed roles, source digest and length errors, symlink and FIFO rejection, and interrupted publication without a completion receipt.
