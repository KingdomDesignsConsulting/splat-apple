# Phase 661 · Living Room source sharpness and bridge intake

The original extraction chose the highest capped Laplacian response from four samples in each 20-frame window. It had no absolute sharpness screen. Review all 286 exact native-resolution JPEGs using a frozen edge-width diagnostic with spatially distributed strong edges and support checks. Narrow transitions at this resolution are graded sharp through 3 pixels and soft through 5 pixels. Across the original set, 280 graded blurred, six soft and zero sharp. All 286 had enough edge support to grade. Width quartiles 7.869, 9.790 and 12.401 pixels. A directional signature occurred on 99 of 256 orientation-adequate images. This does not assign all blur to camera motion.

Re-extract training-video time samples every fifth decoded frame using the same HDR-to-SDR treatment at 1600 × 900. Authenticate the 286 unchanged original still images and maintain time-index identity. Export 1,143 temporal proxies, including 857 frames that fall between the original photo times. The new frames provide geometric overlap for the isolated camera-matching branch. Do not treat them as sharp replacements or read the separate flythrough.

Original JPEG diagnostic `177b868f5a2e4eabbdc66c81d48322c212bad366c679a9b385e18016acb50f14`, bridge extraction `e9c9e020832c9ba115f2473e8c7a9ab65abefe5bae924d0304c5f2eb6e65a085`. Keep videos, images, frame IDs and calibrated geometry private. Reproducible code [edge661.py](../../../../../Native/Flight/edge661.py) and [bridge661.py](../../../../../Native/Flight/bridge661.py).

## Phase outcomes

- **661 · PASS · DIAGNOSTIC.** Confirm extensive blur in the initial JPEGs. Preserve all original photos and stage 857 interleaved training-video frames for geometric registration only.
