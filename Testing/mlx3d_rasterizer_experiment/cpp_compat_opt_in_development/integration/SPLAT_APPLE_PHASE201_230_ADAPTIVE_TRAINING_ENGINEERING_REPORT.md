# Splat-Apple adaptive training engineering report

The campaign qualifies an opt-in fixed-population SH0 trainer for the Mac mini M4. The integrated source reached 50,000 Gaussians at 512×512 for ten steps, across a measured peak of 306.39 MiB. The default renderer and qualified forward package retain their current roles. The experiment branch remains separate from [draft PR #1](https://github.com/KingdomDesignsConsulting/splat-apple/pull/1).

## Evidence dashboard

| Question | Outcome |
|---|---|
| Throughput | Reversed-order 4,096-point 256×256 repeat speed ratios were 1.16× and 1.20×. Complete-scene timing varies by worker. |
| Real images | Fern and Bonsai each used 2,048 points, 12 images and 600 steps on each backend. Final held-out PSNR changes were fern -0.001 dB and bonsai -0.031 dB. |
| Native gradients | Phase 200 VJP retained. Tile order, offsets, and test RGB exact. Quantified numeric gradient checks in Phases 206, 207 and 229. |
| Memory and synchronization | Actual list cap before allocation. One tile count read. Separable DSSIM increases transient allocation. |
| Growth | One bounded clone edit improved held-out PSNR by 0.419 dB on Fern and 0.168 dB on Bonsai. Survivor moments were exact and child moments were zero. Final API remains fixed-population. |
| Recovery | Two 900-step runs with four exact checkpoint round trips and verified next-step rollback and continuation. |
| Local installation | Private wheel with installed-module hashes and independent rendering/training/recovery smoke. |
| Admission | 45 audited workers. Highest admitted sample 34%. Lowest preworker free-memory reading 58%. |

## Sequence and decisions

The frozen Phase 200 study precedes the recorded campaign. Phases 201–205 establish scale, cost attribution, real quality and architecture choice. Phases 206 and 207 test separable DSSIM and actual-count tile expansion, with Phase 212 combined into initialization and Phase 221 into the scale trial. Phases 213, 214, 216–218 assess bounded growth separately. Phase 225 repeats the integrated pair in both orders after Phase 226's initial run. Phases 227–229 test quality, recovery and installation. The [decision ledger](ADAPTIVE_TRAINING_DECISION_LEDGER.json) records every deferred slot and its reason.

## Exact source and environment

Frozen baseline `a1ad058ba912056b1f15414ac1243494d71dd356`. Candidate `2aed0f9d5977ec06f3000fa606b9ffd6970b0906`. Worktree branch `experiment/m4-phase201-adaptive-training`.

| Source or fixture configuration | SHA-256 |
| --- | --- |
| adaptive_session.py | 50e8d40c55575ae2ed57d79835717bfb3c7bae7d6ea13ac27013a4355a698094 |
| bounded_tiles.py | 591df36095b630837500d5e282ee1aca5caf1f83032e34f26a03167d808db459 |
| separable_loss.py | e5b47847dbaa0ea62b49ddccec40da67d35159c50760a8c177b6a4b2a909f9b4 |
| phase166_scene_manifest.json | 3550837c3d52f0e63fe81298c95c22a8c5433831f53659fc5474ff7863cd7920 |

Python 3.13.15 on arm64 macOS 26.7.3 with 24 GiB system RAM. MLX and MLX-Metal 0.32.4, MLX3D 0.3.0, NumPy 2.4.2, Pillow 13.0.0 and tqdm 4.70.1. Crucial dependency wheel hashes and package inventory are archived beside each worker matrix. The audit also checks the protected forward sources.

| Phase | Workers | Max admitted % | Min free % | Raw status | Raw SHA-256 |
| --- | --- | --- | --- | --- | --- |
| 202 | 8 | 27 | 70 | PASS | 162aaa0f019aa7e3e69829d8d7e691a53a7c36ed7019dd811d2e3de175a4fad5 |
| 204 | 4 | 32 | 67 | PASS | aaaf7f6c99029694795973a2bf1351311c4c23ca9406d4fe21c6bdc07bd5942f |
| 206 | 5 | 28 | 67 | PASS | 4b9557a098cd4129aa097ed078f15e2926bbe900b1025b2a8847bfdf05ed0f9e |
| 207 | 10 | 22 | 66 | FAIL | 5e7b66308dd585ba62999e8b30c3cff6e9b26714d727f23f2d26f7b1d959fe94 |
| 218 | 4 | 11 | 63 | PASS | 4c349d1576bfd62f097e89c9ec80a40f89ab2a56978ef422cc1c721a5f2f5d42 |
| 225 | 4 | 11 | 58 | PASS | daf5fcf715e615a68f31dc4d71a7a53709ea56d3a1e4e6f41e7c3c8d6e3d32f0 |
| 226 | 3 | 32 | 59 | PASS | 1357b29c0a1f45f187ea18be8f72c296e4b909addc491f9861576b3a0272b997 |
| 227 | 4 | 34 | 61 | PASS | 1229e78273e3e1f04051ed55af0717230ee56345df2ce3e25ad3d2dabbe25d10 |
| 228 | 2 | 34 | 62 | PASS | 0271109c27fae6e5f0c2a97b6a7a44eb662dc5adca647253c4cf2ae3d0ac25e5 |
| 229 | 1 | 10 | 62 | PASS | 0753a8617eda8a9576ffb0101be2660a8c7cf7f234863f030f451c02764c1253 |

Phase 207’s raw parent rejected a non-frame checksum marker after all ten GPU workers finished. The CPU audit verified the original source, logs and checkpoints, and rebuilt the matrix without repeating those workers.

## Reproduce and continue

Use the [qualification guide](ADAPTIVE_TRAINING_QUALIFICATION_GUIDE.md) for executed campaign launchers and isolated installation steps. Each retained worker log records its exact command. Parent reports preserve admission evidence, source manifests and environment. API support, analytic gradient scope and release decisions are in the [training API](ADAPTIVE_TRAINING_API.md) and [final qualification](PHASE230_FINAL_ADAPTIVE_TRAINING_QUALIFICATION.md).

Keep changes opt-in. The guarded shape limit is wider than the measured envelope. The checkpoint format caps the population at 8,192, and the sustained tests exercised 2,048. Full-resolution quality, higher SH and persistent populations need separate evidence before release. Real images and model files stay local.
