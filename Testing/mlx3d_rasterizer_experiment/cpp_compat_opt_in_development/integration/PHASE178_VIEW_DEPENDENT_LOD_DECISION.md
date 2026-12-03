# Phase 178 view-dependent LOD

**Rejected for integration.** The separate screen-size and opacity heuristic ranks candidates and renders the selected indices in original order. It compares 80% and 50% retained fractions to the exact Phase 155 outputs. End-to-end time includes selection, gather, scene preparation and synchronized render. Alpha ordering and omitted contributions mean approximate output is not covered by the exact contract.

| Scene | Retained fraction | Frames | Worst PSNR dB | Worst SSIM | Worst p99 absolute RGB | Worst temporal MAE | End-to-end paired Δ ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| bonsai | 80% | 12 | 48.46 | 0.9918 | 0.0165 | 0.00121 | +131.154 (+113.318 to +232.126) |
| bonsai | 50% | 12 | 39.62 | 0.9778 | 0.0351 | 0.00261 | +114.103 (+75.741 to +185.011) |
| fern | 80% | 10 | 49.73 | 0.9990 | 0.0014 | 0.00032 | +31.889 (+27.296 to +83.634) |
| fern | 50% | 10 | 32.08 | 0.9737 | 0.1144 | 0.00669 | +30.503 (+25.506 to +82.928) |

PSNR uses RGB range 1 with no clamping and SSIM uses uniform 8×8 windows averaged across channels. The error records also contain MAE, maximum error and the fraction of pixels above 0.02. Temporal MAE compares consecutive residual maps of matching sizes, including repeated shots. No error-map assets were published. The simplest screened policy did not establish an adequate time and quality tradeoff. Larger designs use trained or optimized levels and explicit traversal. This experiment imported no third-party code or models. [Hierarchical 3D Gaussians](https://repo-sam.inria.fr/fungraph/hierarchical-3d-gaussians/) · [Octree-GS](https://arxiv.org/abs/2403.17898).
