# Phases 496–497 · Room support and training quality

## 496 · Geometry screen

The first audited 255-camera reconstruction retains 76,919 landmarks and 657,670 observations. Independent binary and read-only database verification agreed on all four grids. Of 189 shared tracks, 18 missed projection requirements and 11 missed parallax. The remaining 160 met the landmark criteria.

| Bracket position | Outside cell 15 | Other cells with ≥5 tracks | Decision |
|---|---:|---:|---|
| 25% | 132 | 2 | Insufficient |
| 50% | 128 | 4 | Pass |
| 75% | 123 | 4 | Pass |
| Stable cell | 46 | 2 | Insufficient |

Every count clears 29. Two breadth checks fall short of three cells. No new development localization was attempted. Preserve the historical 14/15 on its original map and all 41 sealed final roles.

Use [496](PHASE496_CONTRACT.md) with the pinned PyCOLMAP runtime and phase496_room.py --mode support --wheel WHEEL --root ARCHIVE --out NEW.json. Expected insufficient exit 1. Support SHA-256 `34f6d93a40193e1baf557cae2841e9430de4edd54d28971ac3f5d861d715809e`. Independent log `f7d7dbcc8c6f078674e9249ee8d98fddcdad7e8d26d859797c30521e475c9418`.

## 497 · Training diagnostic

Use [497](PHASE497_CONTRACT.md) with PHASE497_ROOT pointing to the private archive. Run run_phase497_room_quality.py --cpu-preflight --out NEW.json. Bind PHASE497_PREFLIGHT and PHASE497_PREFLIGHT_SHA. Run two separate --attest-m4 launches with new outputs and release the GPU between them. Compare via --compare A B --pins SHA_A SHA_B --out NEW.json. CPU receipt `d569d9c30ce819484f607d4a908e19552178e936e6af7807aa0e2a0796bae3c5`.

| Step | Mean PSNR (dB) | Mean SSIM |
|---|---:|---:|
| 0 | 12.255078 | 0.354194 |
| 239 | 16.810062 | 0.527569 |
| 255 | 16.736231 | 0.525523 |

All 255 training cameras contributed equally. Single seed 20402. Scores declined slightly after 239. The test cannot attribute this to resumption or predict held-out quality. Two train-0251 reference hashes matched. Interactions ranged from 41,873 to 280,494. Both leases closed with 0% admission readings, at least 55% free and at most 599,133,142 sampled active plus cache bytes.

SHA-256 receipts

- A `e6233beaa9677f882c8f702d4e3b38090d67a9da08264362299b1aafa84fca23`
- B `d7d5a74edf59c33e7b46d3ef60b43443657fe4ffad7480f227209d4fc5806be8`
- Exact scores `bbe6cb767377624da38c49c8d2b2b442802cbb94ae81f35b3c815b5b20da687d`
- Comparison `7151258d8951bee81a7663242abacbe334c149499a6ae3aab08c334cc826480e`

## Decisions

- 496 · INSUFFICIENT. Retain 255/255 training registration. Keep development closed pending broader support.
- 497 · PASS · TRAINING ONLY. Two independent runs matched all 765 frames each. Keep population and appearance defaults unchanged.
