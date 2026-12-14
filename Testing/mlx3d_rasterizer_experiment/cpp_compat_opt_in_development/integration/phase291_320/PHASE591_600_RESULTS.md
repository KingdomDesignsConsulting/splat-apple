# Phases 591–600 · v0.65 RC1 and pending presentation qualification

The pacing harness uses two captured starts per scene, with changing yaw, pitch, lateral and vertical displacement, approach and zoom over 600 frames. Measure submitted, GPU completed and presented frames separately. Full run and 150-slot windows must reach 30 actual presented FPS. The user-facing app offers 720p and 360p. Probe.swift verifies changing image samples from a reused blit buffer while qualifying presentation. It leaves ordinary input handling intact.

The display was locked during measurement. The signed 0.6-asset control at 720p completed all 600 frames across 16.741 seconds, with 0 reported presentations. All poses were distinct. Median CPU projection 9.719 ms, stable radix sort 0.451 ms and GPU command interval 2.289 ms. Do not infer presentation from these command metrics. Receipt 55070e9c527a93629cdb01fbc9013d131bfbefb9c0070469e0f8c3d4c40c75ba. CPU projection is the larger measured cost. Preserve the current 48M work cap. No new level of detail accepted.

## Chosen app

Room and Kitchen use the [selected 640 fits](PHASE586_590_RESULTS.md). Retain 350,000 splats with ordinary scalar RGB. The directional M4 synthetic fixture passed at one maximum code value and 0.00420 mean absolute code values (ea2f73528701c11eb17ae1caefa23ab442ed2f130ddad233b469d7b38809de64). Neither final asset uses a directional sidecar. The archived taper is still experimental.

Signed binary SHA-256 7f26bea1382fe25a610a23c312316db65e4f0a1b3dc9c74d56653ab9f3a80458. Package receipt 2b033ba17f18f32033a5259a20ac43652b1bdb9c66cb4ed411ad02ab3ccb803d. Twelve independently reviewed CPU preflights and six package negatives. Clean recovery passed. App relocation to a private path with spaces and Unicode preserved the signed files and both navigation tests. Removing the adjacent library failed cleanly and byte-identical restoration recovered. Installed Build/0.65-rc1 passed codesign, all six file pins, Scene verification and navigation. The older builds remain separate.

## Selected offscreen motion

| Scene | Width | Draw FPS | p95 ms | p99 ms | Worst ms | SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| kitchen | 1280 | 129.75 | 9.271 | 12.367 | 19.544 | f5a2cc954cf790805dab3b892e649c9a7fad2696a3d2241775550cf67b2c9054 |
| kitchen | 1280 | 136.14 | 8.821 | 9.560 | 9.755 | 4a83efe69c1a9a5c025462d9a8ca9e5bdf16c33243ce2e84dca708bc8091bf0f |
| kitchen | 640 | 129.09 | 8.865 | 10.010 | 10.629 | 7a1e39aeedc6b1a5149ca8ba2fd85b2259953c69f7ade1ef6129c70135e09528 |
| room | 1280 | 129.62 | 10.190 | 10.820 | 11.153 | e02b80b2f4962f1fd25160c9c2347dfb6df43cebdb584efe22789d9309a2d395 |
| room | 1280 | 137.81 | 8.447 | 9.099 | 9.904 | af53302456eb4b0eba26d462680ad938c1232f813e981c4be83bebf6e61209e1 |
| room | 640 | 132.97 | 9.094 | 9.607 | 10.303 | 25969520e6fee754840b7f551d3048d9c6b0b3dc80fbfb8e7c678ff44835fc54 |

180 synchronized moving draws per launch, 1,080 in all. The two 720p launches per scene matched all six saved BGRA captures and all 180 visibility, area and attenuation samples. Minimum yield was 5.36 seconds. Peak Metal allocation 41,369,600 bytes and peak sampled RSS 116,932,608 bytes. At 640 × 360 the candidate improved all four archived native anchors, with PSNR gains of 0.009 and 0.778 dB in Room and 1.308 and 1.597 dB in Kitchen. All four SSIM scores rose. Independent scoring log SHA-256 67e8916c9a8ea2c419cf798495e95a4d521cbb856640ec49189cf1a6d9500e6e. These timings exclude presentation and capture writes. Each worker closed and used unchanged resource and sharing guards. The private comparison images show clearer Kitchen toy and mat detail; Room's changes are subtler and soft glass and background blocks remain. No development or final images were opened. No training quality measurements are claimed as held-out evidence.

Run selected.py pace using the [pacing supervisor](../../../../../Native/Flight/Pacing/selected.py) with the pinned package and training receipts. Use --cpu first, then --preflight and a fresh guarded output. Verify two independent 720p runs per scene from the installed candidate on an unlocked display, with at least five seconds between leases. Use 360p as an independently measured fallback if the displayed 720p gate fails. Complete normal startup and navigation after the display checks. Signoff on the final Build/0.65 path follows those checks.

## Decisions

- 591 · PASS · PROFILE. Measure 600 changing 720p draw slots. Capture CPU projection, radix and GPU timings.
- 592 · REVIEWED. CPU projection dominated measured stage times. Prioritize reducing CPU projection work.
- 593 · RETAIN CONTROL. Preserve the current bounded footprint path pending better visual and timing results.
- 594 · PASS · ACCOUNTING. Separate completed and presented frames. Verify rejected, missing and stalled presentation telemetry.
- 595 · BLOCKED · DISPLAY LOCKED. Both scenes passed 720p offscreen. Actual sustained display remains pending on an unlocked Mac.
- 596 · PASS · RC1. Integrate and authenticate the selected 640 Room and Kitchen assets.
- 597 · PASS · REVIEW. Private before-and-after captures and pacing diagnostics are available.
- 598 · PASS · OFFSCREEN. Validate changing frames and GPU pacing at both resolutions. Longer actual presentation remains pending.
- 599 · PASS · PACKAGE. Verify signing, navigation, six negative cases, relocation and clean recovery.
- 600 · RC1 INSTALLED · FINAL PENDING. Build/0.65-rc1 ready for private testing. Final acceptance still requires unlocked on-screen tests.
