# Phases 581–585 · Geometry and close-up review

At 640 × 360 the 0.6 control reproduced the archived matched training scores to the displayed precision. The opacity pilot affected up to 5,227 Room and 1,275 Kitchen splats. It changed PSNR by +0.013 and −0.042 dB in Room and −0.017 and −0.012 dB in Kitchen. All four SSIM values declined. Surface normal contraction affected 128 and 55 splats. The effect on PSNR was within 0.002 dB. Reducing the background shell opacity by 15% changed matched PSNR by −0.065, +0.015, −0.026 and −0.129 dB. These trials did not justify a geometry change. Receipt ba26ebcb9123173f5ae3a4f010c59e8ed124bc58c191888fa0444f057253877f.

Sparse depth witnesses require three observed training landmarks within four pixels of a projected splat center and less than 4% depth spread. Among 15,352 and 5,682 comparable splats in Room, 16 and 5 were more than 15% ahead of the sparse reference. Neither Kitchen view had such a foreground witness among 18,006 and 18,354 comparable rows. The test covers only neighborhoods with sparse track support. Receipt 4be58ee0bdbee74b512b4fd2e53adc475853e6a55c87f9ee613a7654cb81ea50.

Novel camera pairs used two captured starting poses per scene, then shifted the eye and added a turn and field of view adjustment. The candidate fit changed only color. Visibility and coverage matched exactly. Furniture and the Kitchen toy remained recognizable, with soft glass edges, dark surface fragments and granular toy surfaces still visible. No image target exists for these four novel cameras. The visual readback and the matched training scores answer different questions. No development or final access. Receipt de5fb24c573292435b8dd33a8c14a2aa8dc038464bdcbff53beaa418e438424e.

## Decisions

- 581 · REVIEWED. Downweighting 5,227 Room and 1,275 Kitchen candidates did not consistently improve matched anchors.
- 582 · PASS · DIAGNOSTIC. Nearby sparse depths provide a limited witness. Test broader depth and free-view coverage before general cleanup.
- 583 · REVIEWED. Contraction toward well-observed surface normals produced negligible improvements. Retain the existing covariance.
- 584 · REVIEWED. Reducing the background shell opacity worsened three of four matched views. Preserve the shell and require additional training depth evidence for reconstruction.
- 585 · PASS · VISUAL REVIEW. Inspect four novel views using identical positions, different color fits. Geometry limitations still visible.
