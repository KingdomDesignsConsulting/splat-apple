# Phase 617 · Multi-camera background shell color

Keep the selected parent models and rendering path from Phase 616. Choose 16 fit cameras and 12 scoring cameras per scene, deterministically spread over camera centers and viewing directions. Scoring uses the previously reserved training pool with Phase 613, 614 and 616 scores excluded. The baseline and earlier studies already used those captured cameras. The two camera plans and fitted binaries were sealed before scoring.

Retain the Phase 616 visible weight, checkerboard, residual clipping and damped RGB solve. A changed shell row must have support in at least two distinct fit cameras. A changed channel must have a consistent residual sign across all supported observations. Cap changes at eight RGB code values and cap the number of altered shell rows at 512. Keep opacity, geometry, covariance, non-shell rows and the CPU renderer fixed. Use the same immutable parent shell-heavy mask definition for both arms.

| Scene | Rows changed | Improved views | Pooled PSNR change | Mean SSIM change | Shell-heavy MAE change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Room | 111 | 9 of 12 | +0.00376 dB | +0.000042 | −0.15% |
| Kitchen | 137 | 8 of 12 | +0.01187 dB | +0.000289 | −0.48% |

Both scenes passed the camera-win and SSIM gates, but missed the frozen +0.04 dB pooled PSNR and 3% masked MAE improvements. All masks exceeded the 128-pixel minimum. Rendered coverage was identical. A shared shell color explains only part of the visible residual in this trial. The results are training diagnostics, and the first pilot's larger local gain did not generalize to the broader image set. Do not change the qualified assets or infer behavior on unseen camera trajectories from these results.

Independent review verified 48 render hashes, 56 target hashes, camera disjointness, all 248 RGB row edits, the score aggregate and replayed four cameras with exact masks and independent SSIM.

CPU only, 66.67 s, peak RSS 1,091,485,696 B, 56 prepared training images, no raw, development or final reads. Receipt bb2e6a2f01a8f249aa11ab663f60148b1b5870f5c5213c572363a3961283565f. Fit seal 67985a5ac2fbbf33be61a1907fbe1b8acb8cc1e87d9fd587e5ffa511264d89fb. Camera seal 5887cd3fd10c2e7fa814fc69b3a327f6424d0bf2b4936e4937d7c9e1e7aaf3f4. Reproduce with [color617.py](../../../../../Native/Flight/color617.py) against authenticated private inputs.

## Decision

Keep the qualified assets. The wider shell-only fit improves the direction of the error but falls below the frozen impact thresholds in both scenes. Next test whether limited, independently supported foreground coverage can improve the worst visible regions.
