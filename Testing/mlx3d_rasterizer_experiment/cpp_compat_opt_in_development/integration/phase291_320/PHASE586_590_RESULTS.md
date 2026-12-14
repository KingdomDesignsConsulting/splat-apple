# Phases 586–590 · Extended training and model selection

The extended fit reused the fixed replay optimizer. From the 765-step start, 255 epoch-four updates at 640 produced the selected geometry and RGB for both scenes. Additional 640 and 1024 epochs were tested against that checkpoint. The 1024 continuation beat the equal-update epoch-five 640 run on both 1024 mean PSNR comparisons. On the same anchors it lost 0.149 dB in Room and 0.095 dB in Kitchen to the earlier 640 checkpoint. Kitchen's later 1024 fit improved SSIM by 0.0244, so the selection is a tradeoff supported by both resolutions and the broader 51-camera comparison at epoch four. No higher population is justified by the reallocation results.

The final asset choice uses a fresh fit on the epoch-four geometry. Room's constant-color correction improves 0.272 dB over bare 640 and 0.223 dB over the older directional model. Adding directional terms improves only 0.096 dB over the new constant fit, below the 0.10 dB promotion criterion. Kitchen's directional fit improves 0.111 dB over matched constant color but regresses 0.032 dB against the bare 640 model. Bake only the successful Room constant correction and keep Kitchen's epoch-four model unchanged.

| Scene | Selected | 1024 training PSNR | SSIM | Gain vs original 765 | Per-camera wins |
|---|---|---:|---:|---:|---:|
| Room | 640 with baked constant RGB | 23.212 | 0.7693 | +0.726 dB | 41/51 |
| Kitchen | 640 without correction | 21.967 | 0.6200 | +1.084 dB | 49/51 |

Comparison uses 51 training views reserved from the new color fit. The 640 parent used all 255 training cameras. Room and Kitchen remain at 350,000 rows. Independent byte-level verification found Room's update exactly reproduced both clamps and all other fields, while Kitchen and both camera manifests matched their selected parent. Model selection SHA-256 e9ed6a5335a8b43dea111ab428e59bf4088e6761eec4b160f34b65aef5ace6f8. The Room combined fit receipt is 217cb12b531b0afda7766a7a6c255783aed4290b69cabb3f893f80d0d53e9eb2 and Kitchen is 2f069bcca04dcf6ac006ebb10943addbcb9109765efa3da77ab0dbd73f7d4f68. Earlier model heads and the tile taper trial remain archived.

## Decisions

- 586 · PASS. Match 255-update epoch budget with pinned order, resource checks and separate candidate stages.
- 587 · PASS. Complete Room 640 and 1024 fits. Use 640 epoch four and verified constant correction.
- 588 · PASS. Complete Kitchen 640 and 1024 fits. Use bare 640 epoch four.
- 589 · DEFERRED. Keep 350000 rows, since reallocation did not meet baseline gain and larger workloads require a sparse trainer.
- 590 · SELECTED. Verify exact assets and preserve the 51-view evaluation scope.
