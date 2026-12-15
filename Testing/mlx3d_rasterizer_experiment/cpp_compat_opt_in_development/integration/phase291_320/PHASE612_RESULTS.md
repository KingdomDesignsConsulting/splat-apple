# Phase 612 · Native viewport-aware coverage

Two native M4 single runs used 180 synchronized moving draws at 1920 × 1080. Both rendered the same private assets and wide trajectories as the Phase 610 scalar control. The build differs only in the reviewed Engine.swift planner. Mode is offscreen, with the display locked. All file hashes, resource checks and both leases passed independent review. Admission high was 0%, and the workers yielded for 5.518 seconds between leases.

| Scene | Draws per second | p95 draw ms | PSNR gains versus uniform 1080p | PSNR gap versus 720p |
|---|---:|---:|---|---|
| Room | 142.16 | 9.318 | +0.237 / +0.797 | −1.238 / −2.587 |
| Kitchen | 144.91 | 8.812 | +0.688 / +0.753 | −1.746 / −1.379 |

The four anchors use Lanczos redownsampling to the same centered, authenticated 1024 × 576 training RGB. SSIM and luma edge error improved versus uniform 1080p on all four. The common Room vertical framing difference relative to the reference is roughly 0.51 pixel at this scoring grid. Both compared modes use the same calibration. The two 720p and 1080p motion paths differ, so avoid timing comparisons across them. No inference of displayed throughput or stable timing from the two runs.

The prototype fills more small gaps around the Kitchen toy and Room furniture. Blocky background surfaces and dark or reflective geometry remain. Preserve 0.66 RC2 for use and use this planner as the next higher-resolution quality candidate. Peak allocation 45,858,816 B, peak process RSS 127,008,768 B, maximum projected area 47,999,998. Signed package 9e517d839f27b57fff9b418bed8268700b7f8cf88aa04113a54eb37fe7e19bd8. Room receipt d32a06a2e94f3aae1c10155240f6cf05a3e565ac5fcc8cf11c1c71002f217fc9. Kitchen receipt 527c83eb00018922035520eb09177acf6caac9c24157fee806fd30ec9c3a2a54. Independent matched score audit 531006092dbf8ad71e2a10dd39205901a0921442efb3f2aab8376d683fba32ac. Direct score receipt b893b1561dd993c97b8540d3ceae894494957615bda6191f82c76fb5fcc8f541.

Use [clipped_only.py](../../../../../Native/Flight/HD/clipped_only.py) to generate and sign the exact isolated app from the reviewed RC1 library and preparation receipt. Run its guard CPU preflight before scheduling separate offscreen 1920 jobs. The tapered compositor and SIMD planner remain separate experiments.

## Decisions

- 612 · PASS · EXPERIMENT. The clipped-only native planner improved all four matched 1080p anchors under the same work bound. Retain it for quality follow-ups and keep 720p as the reference.
