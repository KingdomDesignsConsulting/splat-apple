# Phase 654 · Kitchen depth-layer contributions

Investigate the reported translucency of the Kitchen bulldozer and tabletop. Analysis uses a verified historical clipped 1080p CPU replay at one Kitchen training anchor plus two nearby calibrated training images. Select fixed object-interior regions from the prepared photo. Estimate local surface depth with three close registered landmarks and an independent held landmark subset, then recheck agreement and visibility after reprojection. Report only supported pixels. Nearby angles share the capture and training history.

Trace final visible source-over weights by candidate front, local surface (within ±6% of the registered surface depth), rear local and synthetic shell. Also compute the near-layer opacity when composited by itself. The rear-local layer is geometric and does not identify floor semantics. Shell categories follow the model's row layout. A pixel can have near-total alpha while still receiving considerable rear color.

| Region | Mean isolated surface opacity range | Mean visible rear and shell color weight |
| --- | ---: | ---: |
| Bulldozer body | 93.62–93.95% | 6.04–6.35% |
| Bulldozer bucket | 96.30–96.68% | 3.15–3.45% |
| Left exposed wood | 94.12–94.78% | 2.71–3.44% |
| Right exposed wood | 85.06–85.14% | 13.52–14.27% |

On pixels with substantial rear contribution, replacing that RGB contribution with the estimated near-surface color lowered prepared-photo error in all three angles for the bucket and left wood. The body effect was smaller and the same test worsened all three right-wood angles. At the principal angle, the bucket's conditional mean RGB absolute error went from 17.39 to 14.03 and left wood from 18.12 to 14.35 (8-bit code values). This surrogate holds the existing weights fixed. Real opacity changes can affect visible structure, so test them against protected neighboring regions and distinct scoring cameras.

This investigation supports a narrowly targeted optical test. Retain the exact installed models. No raw, development or final reads. Receipt 07312dbc02ba991f0351f405b6df3c51e2e0680873d177d75937e3e33c1f4016. Reproduce with [layer654.py](../../../../../Native/Flight/layer654.py) and [layer654.cpp](../../../../../Native/Flight/layer654.cpp).

## Phase outcomes

- **654 · PASS · DIAGNOSTIC.** Rear color reaches the bulldozer and tabletop through incomplete near-layer opacity. Follow with a small selected opacity test while protecting neighboring surfaces.
