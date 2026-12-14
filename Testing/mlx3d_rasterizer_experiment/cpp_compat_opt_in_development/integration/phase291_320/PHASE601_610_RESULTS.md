# Phases 601–610 · Native 1080p RC2 and bounded UHD results

## Installed package

Private `Build/0.66-rc1` passed ad hoc signature, exact package checksums, library, navigation, six negative fixtures and clean recovery. The app defaults to a 1920 × 1080 drawable and offers 720p and 360p. It carries the same two 350,000-splat models as 0.65 RC1. The arm64 executable SHA-256 is b473ad73198f357997dd6ebb12d6774184892780af0824df948d29ea8e699cc2. Staged package 6cfcb5459369b2192477fa7c82ed6ae5a0b0a6c6255637cf56b1955158ed668a. All eight installed CPU preflights passed. Inventory manifest d843162f4aaca18196a5b7aa8a80639b02265fc878efd377e45103e73ce42f67.

The screen lock flag remained set. The on-screen 1080p harness is ready at 36 Hz for the 30 FPS gate and 72 Hz for the 60 FPS gate. Neither displayed rate was measured. Offscreen signed frames are tested under the 15% admission ceiling, 20% free floor, 13 GiB budget and 48M conservative rectangle cap. Triangle Splatting gets at least five seconds between GPU leases.

## Quality and budget

Render 180 wide moving draws and 12 warmups per scene and resolution with the same assets and identical trajectory. Keep six captures per job. 4K uses an explicit offscreen flag and has no interactive size selector. Authenticated prepared RGB was cropped to 1024 × 576. Native renders were downsampled to the same grid with Lanczos.

| Scene | Resolution | Offscreen draws/s | p95 ms | Minimum footprint multiplier | Training PSNR pair |
|---|---|---:|---:|---:|---|
| Room | 720p RC1 reference | — | — | — | 23.92 / 23.58 |
| Room | 1080p | 126.49 | 9.44 | 0.406 | 22.45 / 20.19 |
| Room | 4K | 129.83 | 9.75 | 0.223 | 15.04 / 14.84 |
| Kitchen | 720p RC1 reference | — | — | — | 21.58 / 21.24 |
| Kitchen | 1080p | 130.06 | 9.58 | 0.393 | 19.15 / 19.10 |
| Kitchen | 4K | 128.16 | 9.93 | 0.216 | 12.15 / 11.53 |

1080p p99 was 9.59/9.73 ms and worst draw 11.18/10.32 ms. At UHD the peak observed allocation reached 71,319,552 bytes and RSS 183,484,416 bytes. A strong 4K draw rate under the area cap coincides with visibly broken coverage and lower scores. Keep 4K an experiment. The release candidate offers 720p for improved coverage on these anchors. No final or development data accessed. Native quality receipts 3258724529ab6cc2853cf9e24cb560ddd6a3a91a4dc5f244c2ef6439247017a9 and bfee5ab6ed766192486a52d059ea62600ccd0f2d25118391c0c6de235307507a.

On CPU, clipping the rectangle work estimate to the viewport and respecting the alpha threshold improved all four 1080p anchors. Pooled per-scene mean gains were 0.580 dB Room and 0.778 dB Kitchen at the 1024 reference width. Coverage increased too. The more detailed edge allocation option increased errors in Room. Opacity-aware bounds alone helped three anchors with a small loss in a Room anchor. All work limits were retained. CPU receipts 8b3d7a43d43d6347bf5a6f2e84ebccc98e7864e5db502abc802f358a8aa0d0d2 and c180f8cfd82dd7799c828dc91348485cc645759d3cdb5a40842d8ea38ce430a1. Keep the viewport-aware candidate separate from SIMD while assessing performance.

## Projection optimization

SIMD candidate preserved bitwise projected outputs, work, order and scale on 2,040 paired poses and 13 synthetic size boundaries. CPU planner medians fell from 4.794 to 3.697 ms for Room and 5.150 to 3.970 ms for Kitchen at 1080p. No new per-frame allocation or thread is required. Receipt 9b43dacbdf4dbbc7930ec7610ffd44845de778f9c3b4690153f0d1ebe607a332. Keep release and prototype builds separate so changes in presentation, quality and CPU cost can be attributed.


Two native SIMD workers produced 150.90 draws/s for Room (p95 7.976 ms) and 146.51 for Kitchen (p95 8.118 ms). Compared with the scalar signed build, all six captures per scene matched byte-for-byte. Visibility, area and attenuation series matched for 360 samples. GPU allocations matched. Kitchen peak RSS increased by 851,968 bytes, with both runs comfortably within the cap. One run per arm and scene does not establish stable speed. Receipts 8c461bbf85cca42f5923d530dbecaa9e575cd160bc16b7bd81420ff421714794 and 500316a7a00b176cda08a4b8ff68fc2b56adb6d26fee38ce9897219dfaffcbaf. All six GPU leases closed. Install the same signed binary in Build/0.66-rc2. Bundle version remains 0.66 and build number 605 for the exact tested binary.

The separate Swift viewport-aware planner passed 240 real camera plans and 10 stress cases up to 400,000 rows. Work stayed bounded with maximum counted centers 46,062,720. It matched the 640 and 1280 original planner bit-for-bit. At 1080p the median extent scale rose from 0.43984 to 0.51311 in Room and 0.43547 to 0.51305 in Kitchen. Projection CPU medians increased to 5.08 and 5.76 ms, respectively. Its conservative one-pass polynomial differs from the tighter diagnostic CPU allocation. It requires its own native quality and time qualification. CPU receipt 0ab4c5e1eea8478476d34306fef23ffb799a7b169021ce6240f182b43264a053.

The one-thread CPU UHD diagnostic also produced all eight verified 3840 × 2160 images, comparing the detail-biased and viewport-aware policies. Clipped PSNR was 15.48/15.08 in Room and 12.85/12.27 in Kitchen against prepared 1024 training crops. This improves on the scalar UHD diagnostic at the same poses, while leaving a large deficit versus 1080p. CPU report d3606bc3246fa732c0b55ce0437eebf4d095cae27c863b6cdb3247c46aff5b12.

The installed SIMD package passed eight fresh CPU pacing preflights at 36 and 72 Hz. Inventory SHA-256 07a3450568306b4a52c3f34653c41ba4ca729d3a563eae479826096d9998c99e. When the display is unlocked, run the signed installed 36 Hz pair per scene before scheduling 72 Hz. Keep separate output directories, real presentation callbacks, a 150-slot sustained gate and the existing shared GPU admission.


## Decisions

- 601 · PASS. Verify RC1 package and scene identity.
- 602 · PASS. Select 1920 by 1080 in the isolated app. Keep 720p and 360p available.
- 603 · REVIEWED. Viewport and opacity-aware clipping recovered training detail under the same 48M cap. Keep opt-in for native followup.
- 604 · PASS OFFSCREEN · DISPLAY PENDING. Verify both 1080p outputs and independent timing. Locked display blocks on-screen test.
- 605 · PASS · RC1. Install the signed scalar 1080p app in Build/0.66-rc1.
- 606 · PASS. SIMD planner exact and faster in CPU sweep and paired offscreen comparison.
- 607 · DISPLAY PENDING. Prepare both 36 and 72 Hz pacing modes. Actual presentation remains unmeasured.
- 608 · PASS · OFFSCREEN. Verify 3840 by 2160 captured frames and resource bounds in both scenes.
- 609 · REVIEWED. Reject interactive 4K promotion due to coverage loss and lower matched scores.
- 610 · RC2 INSTALLED · DISPLAY PENDING. Install signed SIMD candidate and document the remaining display and coverage gates.
