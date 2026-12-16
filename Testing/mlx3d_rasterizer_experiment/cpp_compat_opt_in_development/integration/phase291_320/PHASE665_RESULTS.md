# Phase 665 · Expanded Living Room fit and PLY export

Fit the expanded original-only Living Room map from Phase 662 through the existing bounded CPU appearance path. All five map files in the user copy and private checkpoint matched the frozen receipt. Exactly 248 of the 250 registered original poses meet the existing landmark-support floor; only their SHA-verified original RGB inputs entered the fit. Bridge, replacement, and flythrough photos contributed no appearance pixels. The appearance pass retained its bounded 384 × 216 input settings. The original capture blur continues to limit texture detail.

Export 147,442 Gaussian splats, including 70,582 sparse input landmarks, as a standard binary little-endian 17-field PLY. Independent review reconstructed all 248 training RGB arrays byte-for-byte, confirmed preserved positions, and checked SH0 color, opacity, quaternion normalization and covariance. Write a separate Living Room expanded PLY to the existing private model folder. Exact local readback verified. No app packaging or held-out performance evaluation performed.

Map receipt `ebdb62308996d9784cce2e0ab497749a95109497b37734fb044236082992df14`, fit `cb893af5587f577577b38878c4f4fa85660b57279e49eef18a56a9732f56f207`, portable PLY `ade4d66f812b6dde41eb949da95cfd5b95c264489ae2fd080fdb77a9452ecc3f`. CPU runtime 19.87 seconds and peak RSS 400,457,728 bytes. Geometry and pixels stay private. [Fitting code](../../../../../Native/Flight/living659.py).

## Phase outcomes

- **665 · PASS · PRIVATE PLY.** Fit the 248 supported originals and verify a separate 147,442-splat expanded PLY.
