# Recovering the Phase 339–342 archives from GitHub

Use the immutable published GitHub commit for each archived role. Separate working directories keep historical harnesses and their imported modules together. Phase 345 changes the prepared trainer, streamed trainer and preview module. Running an older wrapper from a newer checkout would execute or record different source.

| Historical role | Published commit | Entire Git tree |
| --- | --- | --- |
| Phase 339 wheel payload, originally frozen at Phase 337 | `824a5ff6a78f9e91cf4309e40814986e8990ea77` | `fc96f93c35eaa46cf90c8ffc5b9dbf6f6f15f832` |
| Phase 339 wheel builder and installed M4 harness | `1ee387e016233689c278092d9f622609bf3f4b99` | `d4d7782db7ec1ac3775b1d91f4e7efcea2e79884` |
| Phase 340 corrected-preview fixture and runner | `356db4631212b5df8304acafc0c10476ea943047` | `16f889b78b7d7fc2bd1396a4ddebbecb9d06ec3a` |
| Phase 341 streamed fixture and preparation sources | `c45c04044c1ebb5e09c3be3eba3a78d1ae13a674` | `e86bc5ca350598783f5bcddbb1db486398fb3110` |
| Phase 342 runner and verified result | `8d0cc5c848ab1804cb5ab70a480f3a73877132d5` | `7a8257d72ef0af8cf98c260f8abccd6ab0d4bbdd` |

From an authorized project GitHub clone with these objects, inspect a row with `git --no-replace-objects rev-parse --verify '<published SHA>^{tree}'`. Use `git worktree add --detach <new-directory> <published SHA>` for the historical source. If an object is absent, fetch the named published commit from the project remote.

## Recover the historical wheel

The archived Phase 339 builder reads a local commit ID (`52150b00a95b42dd8e9ed7c20f2b98ed445a911f`) and GitHub publishes the same entire tree under the Phase 337 commit in the table. The recovery entry point resolves the published GitHub commit, verifies its full tree, invokes the original byte-pinned package builder against that immutable source and checks the complete wheel checksum. It creates a fresh directory. From the checkout containing this guide, using the project CPython:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
python "$d/phase291_320/recover_phase339_github_wheel.py" --repo . --wheel-dir /tmp/splat339-recovered-wheel
```

The archive wheel SHA-256 is `3933d3de7284be9b17c25fd1c1186b82ee5ab3e13872d2821f0f4531ebfab88e`. An offline reconstruction from a temporary object database containing only the archived tree and its contents reproduced all 21 payload hashes and the entire wheel. The local commit object was absent from that database. No training or physical tests were repeated.

For an exact historical CPU or M4 harness invocation in the future, use a **dedicated disposable GitHub clone** at the Phase 339 harness commit. Its archived code also reads the local-only ID in subprocesses. In that disposable clone only, after verifying the published Phase 337 tree, create the local compatibility ref with `git update-ref refs/replace/52150b00a95b42dd8e9ed7c20f2b98ed445a911f 824a5ff6a78f9e91cf4309e40814986e8990ea77`. The archived code then resolves its original object selector to the same GitHub bytes without a source edit. Keep the clone private. The recovery entry point above needs no compatibility ref.

## Historical inputs and outputs

Phase 340 generates deterministic synthetic fixtures from its pinned checkpoint codec and executes the preview module in the archived checkout. Phase 341 additionally needs the private Phase 336 prepared data, Phase 329 training-image map and authenticated Kitchen training images. Its preparation code checks the source pins and emits the Phase 341 receipt `a7c2514b2cedda32c40a0312749dfaee100caad03455fed6b9a0a06a3a458614`. Phase 342 authenticates this receipt and uses the original 255-view prepared store. Its restored endpoint is `4e5026cda9cc39841eac97e720d1fb7b477efbc34d5d595410b710eb5fb0daf9`. Dataset access, original native dependency wheels and process logs each require their own retained inputs. Consult the individual phase contracts for their original prerequisites and M4 admission rules.
