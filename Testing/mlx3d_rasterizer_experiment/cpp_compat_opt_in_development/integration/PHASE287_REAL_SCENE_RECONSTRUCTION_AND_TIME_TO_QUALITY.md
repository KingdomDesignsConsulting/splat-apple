# Phase 287 — Real-scene reconstruction and time to quality

Two independent, counterbalanced seed blocks per scene used matched 4,096-point initialization, bitwise equal initial RGB, 256×192 pixels, 15 training views, five development evaluation views, and 600 steps. Both modes use the frozen objective and may select different dynamic edits. Supplied scene maps include observations outside the training subset. These scores describe reduced-resolution development views. Timing includes development evaluation every 60 steps.

| Scene and block | SH0 PSNR / SSIM | SH1 PSNR / SSIM | SH0 / SH1 elapsed (s) |
| --- | --- | --- | ---: |
| Fern 0 | 23.4969 / 0.80223 | 23.4703 / 0.80112 | 8.784 / 7.816 |
| Fern 1 | 23.1930 / 0.79885 | 22.4853 / 0.78982 | 7.812 / 9.037 |
| Bonsai 0 | 13.0098 / 0.36773 | 12.7855 / 0.35917 | 9.901 / 10.585 |
| Bonsai 1 | 13.5689 / 0.36595 | 13.0480 / 0.35076 | 9.330 / 9.914 |

For Bonsai 12.938 dB, SH1 first met the target at step 180 (3.130 s and 2.675 s). SH0 met it at step 300 (5.182 s and 4.484 s). Both Fern modes first met 21.571 dB at step 300 in both blocks, with mixed time deltas. These times are observed upper bounds on threshold crossing. The equal-time analysis uses the latest sampled observation within the earlier endpoint's elapsed time in each block, so the corresponding evaluation steps can differ. Its PSNR and SSIM also favored SH0 in all four blocks. [Matched time and memory data](qualification_evidence/phase261_290/phase287-contrasts.json)

All eight verified receipts reported exact stored-state restoration and bitwise next RGB. One initial Bonsai SH0 attempt exceeded the unchanged numerical continuation tolerance on two quaternion components (largest violating absolute difference 3.4394e-5). The same worker passed on a fresh run. This is evidence of variability in the continuation check and does not establish exact long-trajectory determinism. The successful matrix reused six receipts and ran two fresh workers. The original failed report and log remain private with SHA-256 66733b7b2542607e079c35c7cd0a4a0266c7f63647597c4ff5b909c621f7dccc and 5e136359bff08436f0e9c4a90e22294b73db819ec82086ce020809a709fbbd3f.

Retain SH0 and the original dynamic policy. Keep SH1 math and checkpoint support for opt-in research. Defer higher degrees until a better controlled reconstruction result justifies them. Phase 200 and Phase 230 have separate fixed-population evidence. The four-cell Phase 262 test is the fresh fixed-population comparison in this campaign. The benchmarking protocol does not directly compare those older runtimes or the independent Triangle Splatting study. [Verified audit](qualification_evidence/phase261_290/phase287-audit.json)
