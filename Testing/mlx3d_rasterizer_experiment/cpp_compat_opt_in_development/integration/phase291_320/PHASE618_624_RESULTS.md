# Phases 618–624 · Foreground opacity fit

Reuse the Phase 615 visibility maps. Define a possible gap as at least 0.25 shell weight or less than 95% accumulated alpha. Support needs at least three distinct observed tracks within 48 pixels with a depth range no more than 8% of their median. Phase 620 eligibility also uses multi-camera tracks and a center depth within 5% of the local track median. The gate models local support, not ground-truth depth. Gap residuals were higher than non-gap residuals at all four anchors.

The Phase 619 pose-only plan removed earlier geometry and color scoring views and froze two disjoint roles per scene. Pixels with real composited foreground contribution nominate interpolated rows through a local continuous opacity derivative. Require at least two distinct fit observations with positive support. Increment each selected eligible row's opacity by 0.0625. The matched shuffled controls change the same number of separate eligible rows by the same increment. All other bytes remain fixed. The foreground treatment and controls were sealed before scoring. The diagnostic uses the conventional 1024 × 576 CPU path.

| Scene | Improved views | Pooled PSNR change | SSIM change | Masked MAE reduction | Maximum projected boxes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Room | 11/12 | +0.0399303 dB | +0.000055 | 1.79% | 35,201,740 |
| Kitchen | 12/12 | +0.0363315 dB | −0.000912 | 1.13% | 35,960,163 |

Compared with untouched parent at fixed projected work. The realized average composited fragment count increased around 0.04% in Room and 0.06% in Kitchen. The fitted treatment beat the shuffled arm globally and locally in both scenes. Both failed the +0.04 dB pooled and 3% local gates, and Kitchen additionally failed the nondecreasing SSIM gate. Independent review verified 72 PNGs, sealed isolated binary edits and score arithmetic. A separate set of 24 malformed mutations was rejected. CPU only, no development, final or raw reads. The previous base already saw the prepared training images.

Evidence chain by phase: 618 `87b25f0900fb617a949b9a8f2e20bd800638255a9d81bf53f530f13dc772fc45`, 619 `9131e76ae780e747adab43a710cdf39daa96032a27822c367e5337f76e4efde1`, 620 `875aeca48beed78165631f992052de47b8ee11cb22fd9906ee891b91bded5ecb`, 621 `b8a50cb9f96f67a1ab6448ed681e981ec0a6fb59dc32c79449eb3f55b9f6d6eb`, 622 `d041906783663d8804b84c6348a09f4f144ab1a16b1818f94654f51742479222`, 623 `e9281cddf3e053dfdfbceacc1f0f2cc5041bb19ee6b23bed08468efa1b1c2c86`, 624 `d2b086f53b090ddc66baa21e1a45e04a9031fad47229c09036f09a648ce544f0`. Reproduce with [coverage618.py](../../../../../Native/Flight/coverage618.py), [split619.py](../../../../../Native/Flight/split619.py) and [opacity620.py](../../../../../Native/Flight/opacity620.py).

## Phase outcomes

- **618 · PASS · DIAGNOSTIC.** Find 47,323 supported gap pixels across two Room anchors and 148,356 across the two Kitchen anchors.
- **619 · PASS · FROZEN.** Seal 16 fit and 12 reserved scoring cameras per scene, the mask and thresholds before candidate scoring.
- **620 · PASS · FIT.** Generate bounded existing-foreground opacity fits for 3,659 Room and 4,096 Kitchen interpolated rows.
- **621 · PASS · CONTROL.** Generate equal-count disjoint shuffled controls within the same supported pool and verify exact increment count and unchanged footprints.
- **622 · FAIL · EFFECT.** Room gains 0.0399303 dB and cuts masked MAE 1.79%. It misses both effect thresholds.
- **623 · FAIL · EFFECT.** Kitchen gains 0.0363315 dB and cuts masked MAE 1.13%. Structural similarity also falls.
- **624 · REVIEWED · REJECT TREATMENT.** Retain the qualified models. A fixed opacity gain on supported interior splats is insufficient. Separate projection allocation from missing surface support for remaining errors.
