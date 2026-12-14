# Phases 566–570 · Calibrated progressive training

CPU preparation authenticated 510 staged training JPEGs and all 510 lower-resolution archive targets. No upsampling was required for the 1024 level. Room native dimensions were 1557 × 1038, Kitchen 1558 × 1039. Across both scenes and three widths, read back all 1,530 prepared RGB frames. The total private preparation size was 1,740,724,608 bytes. Independent camera checks matched all extrinsic matrices, preserved the pixel centers and detected at most 2.27e−13 px difference in recalculated intrinsics. Target report SHA-256 52d818623b6a17e8a2df02678296136b78f80164b7d136374460ecc657bdb77b, calibration receipt 7746d36fac9a59d9b9b41448abbaea40c35d0316ada704acc63a26ef38a86f96.

The original 640 run stopped at the 12-million materialized-ray bound. Its partial artifacts remain in the archive. Retain the original learner. The new replay path does forward visibility, then replays rays in the same accumulation order with a shared final image, one buffered ray and a hard 48M accepted interactions per path. It matched all 510 control ray counts, both model files and all eight 384 comparison PNGs byte for byte. Peak accepted interactions at 640 were 12,442,756 and 14,542,163. Replay receipt 141bd5473c31ceb54dbf71489cb9c2a9ff40ad18a79a6924c2eaf7a67f7aabfd.

Matched 255 updates at 640 in epoch four improved over 384 by 0.230/0.706 dB on the old/new Room grids and 0.647/1.392 dB on Kitchen. All four new-grid SSIM comparisons improved. Compared to the 765-step base, epoch four at 640 gained 0.482/2.061 dB on the 1024 grid. The extra 640 epoch decreased new-grid mean PSNR by 0.711/0.289 dB relative to epoch four. Preserve the earlier checkpoint for selection. Training comparison SHA-256 e97997a0bad25a91232e0413fd34cf4140bc3474243ae85d834b2ca393035eeb. The evaluated target scenes use the two matched anchor crops each. No development or final reads.

At 1024, per-frame acceptance peaked at 31,041,932 Room and 34,883,221 Kitchen interactions. The 1024 continuation improved over the equal-length second 640 epoch on the 1024 grid by 0.561 and 0.193 dB. Both still fell below the earlier epoch-four 640 candidate on mean PSNR by 0.149 and 0.095 dB. Continue using epoch-four 640 as the asset selection input. 1024 receipt b33e553de26c826417d9a1bdefa72895299b588f40b5ac0544b607ef50e8e881. The report preserves the paired lower-resolution results, which also showed no consistent gain across scenes.

## Decisions

- 566 · PASS. Prepare and verify all 1530 training targets at native-supported widths.
- 567 · PASS. Preserve 510 world-to-camera transforms and verify intrinsics and RGB digests independently.
- 568 · PASS. Freeze identical per-epoch camera order and 255 updates per arm. Keep matched 384 reference.
- 569 · PASS. Replace materialized rays with numerically exact replay in isolated 640 and 1024 experiments.
- 570 · PASS · SELECT 640. Select epoch four at width 640. Further 640 or 1024 updates missed the earlier anchor quality.
