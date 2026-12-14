# Phase 406 installed Kitchen qualification

Phase 406 passed a fresh installed Kitchen run on seed 20403. The opt-in subgroup trainer used its candidate kernel in all 600 backward calls and matched the complete step-600 checkpoint from all six Phase 393 controls. Lead accepted after independent P406-R readback. [Frozen contract and reproduction](PHASE406_INSTALLED_KITCHEN_CONTRACT.md) at 57f47baaeefcd382b88ec105891782b8a24e1ea6. Preserve the [Phase 393 retry and original failure](PHASE393_KITCHEN_SECOND_SEED_RESULTS.md), [Phase 390 compact control](PHASE390_INSTALLED_COMPACT_LOSS_RESULTS.md) and [installed Room qualification](PHASE405_INSTALLED_SUBGROUP_TILES_RESULTS.md).

## Observed result

One fresh isolated installation of private 0.5.0.dev404 on Apple M4 with 24 GiB, macOS 26.7.3 arm64, CPython 3.13.15, MLX and MLX-Metal 0.32.4 and MLX3D 0.3.0. One fresh worker, zero reuse, no resume. The installed module provisioned the verified tile kernel once, with zero consumer mismatches. CPU preflight authenticated 95 sources. The native manifest covered 119. The control comparison also rejected a missing pullback trace in CPU testing.

- Kitchen 4,096 start at 640 × 480. Exact 600 exposures across the 255-view sampler, wraps at 256 and 511, edits at 120, 240, 360, 480 and 600, 19 active steps and 19 pullbacks.
- All six archived controls matched the entire training receipt except elapsed time, the preview descriptor, internal frame hash, final loss hash and checkpoint bytes. The comparator also decoded all 19 fields against the compact reference.
- Dual admission 10% then 0% separated by 2.12 seconds, 58% free at admission, 35% minimum across checks. All 30 in-training thermal and memory checks passed. Peak sampled active plus cache 6,535,124,210 bytes under the observational 13 GiB ceiling. Cache limit 6 GiB. Peak backward interactions 1,201,520 and active replay visits at most 687 under the two-million bounds. Four-second settling and owner closure verified.

## Private evidence

Retain results/phase291-320 CPU run 20261214-073819 and native run 20261214-073909, their commands, logs, adjacent artifacts, offline wheel and independent audit locally. No raw, development or final image evaluation. The nine signed samples lack a Phase 393 intermediate oracle. No intermediate gradient parity, public preview, speed or quality claim.

| Record | SHA-256 |
| --- | --- |
| CPU preflight | 8559939488042a14b50a98b1ee892d940efce28b3fe2c293979d7a7b0db6b411 |
| Native supervisor | e67c7819e08c93a5bf2347f3eeb71223b0b1c0ffae3ffdf4e53b5e27fe2cb4da |
| Command script | f996af2696fc6f3882b4cdf3b3f9b2529bf597f4c543d007fdcdbe46e90d5176 |
| Native log | 82cdefd0d7bbf2d5f0988e19fcfa7e1b0b09323b1141bf1ee704d3988cbc1a48 |
| Manifest | 486e95b9199b9eea12a7b7732f010ab63e0fa719cc5410b56f571f15f606deb7 |
| Runtime inventory | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |
| Tile witness | d0ebd3a6f185a22b7ef71790ab06dcd4094a045f0acd6683ec0848afe01471fd |
| Independent audit script | 405fc3b453a14895d7f93275c103736ea41a34592962060df0759a08df897c58 |
| Checkpoint | 0e57280d0ddc0563b0d5cf79710de6be0dd735f0d1d57da3d84288f0d49db629 |
| Final loss | 5675b7b8ca1222a43e994ede5dfdc8cd247c9d382bb1a3e2a084563b1af11fce |
| Internal frame | 9e461cd76a8399df17e05afabc8a306ed99b3ffc88a26e082ef81f6a727dda5f |

## Decision

Next reprofile synchronized complete updates on Kitchen and Room against the Phase 390 compact control before selecting another optimization. The prior attribution predates the subgroup change. Keep this trainer experimental. Broader renderer and non-M4 gates remain separate. Room development stays at 14/15 with 41 final views sealed.
