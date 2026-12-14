# Phases 501–550 · Splat Apple 0.6

Private Splat Apple 0.6 (550) added native free flight, orbit and 255 captured camera poses per scene. The installed viewer presented Room at 29.76 FPS and Kitchen at 29.80 FPS at 1280 × 720 on the test M4, above the 15 FPS target on short paths. Keep 640 × 360 available. Both 350,000-splat models improved the four matched training views. Reflections, close-ups and weakly observed surfaces remain limited. No held-out quality or public release claim.

[Results, hashes and reproduction](../../../../../Native/Flight/RESULTS.md) · [Controls](../../../../../Native/Flight/README.md) · [Measurements](../../../../../Native/Flight/Motion.json)

| Phase | Work | Outcome |
|---|---|---|
| 501 | Reproduce the four original previews against training targets | Reproduced all four native training views and interactions. |
| 502 | Audit pose axes, focal lengths, principal points and normalization | Recovered matching image hashes across old and new camera maps. Verified all 510 poses. |
| 503 | Measure Gaussian footprints and screen coverage | Measured 758 and 577 capped projections on Room. |
| 504 | Compare tile boundary discontinuities to source targets | Found 171 and 166 omitted-strip opacity witnesses on Room. No single-cause conclusion. |
| 505 | Establish visual failure criteria and preserve controls | Require matched detail, coverage and motion checks alongside timing. |
| 506 | Implement an independent continuous Gaussian reference | Independent non-tiled CPU oracle and nine-row synthetic fixture established. |
| 507 | Test depth order, transparency and occlusion | Verified depth ties, anisotropy, occlusion, clipping and opaque output. |
| 508 | Check projection derivatives numerically | Perspective finite differences agreed within 3e-9. |
| 509 | Check color and opacity gradients numerically | Color, alpha and covariance finite differences agreed within 3e-9 on the fixture. |
| 510 | Decide whether to retain the original training renderer | Preserve qualified training path. Use a separate continuous viewer. |
| 511 | Authenticate the complete Room training map | Room map verified with 76,919 landmarks. |
| 512 | Authenticate the complete Kitchen training map | Kitchen map verified with 181,092 landmarks. |
| 513 | Restore full landmark populations | Initial full populations loaded without changing archived controls. |
| 514 | Estimate local surface shape and anisotropy | Local anisotropic covariance validated positive definite. |
| 515 | Fit appearance from training observations | Robust observation fit evaluated but inadequate alone. |
| 516 | Check occlusion and filter inconsistent samples | Filter depth jumps and require agreement from two additional cameras. |
| 517 | Test additional density with bounded memory | Densification bounded to 350,000 rows per scene with seed 20402. |
| 518 | Measure Room reconstruction against training targets | Dense Room missed baseline on one matched view. |
| 519 | Measure Kitchen reconstruction against training targets | Dense Kitchen regressed on both matched views. |
| 520 | Select viewer candidates and document remaining gaps | Reject unrefined pair. Fit appearance, opacity and scale. |
| 521 | Define native scene and camera format | Pin row layout and normalized camera convention. |
| 522 | Pin private scene inventory and reject corruption | Reject missing, corrupted, extended, symlinked, swapped and damaged pose inputs. |
| 523 | Implement resident Metal buffers and runtime shaders | Use resident Metal buffers and runtime-compiled shaders. |
| 524 | Implement perspective projection and near-plane guards | Project with a 0.01 near plane and 128-pixel half-extent bound. |
| 525 | Implement depth ordering and visibility | Use stable two-pass depth radix order with near and frustum checks. |
| 526 | Composite continuous ellipses with bounded footprints | Apply 3.33 sigma support, source-over blending and 48M area ceiling. |
| 527 | Verify native output against independent reference | Maximum synthetic RGB error was one level. All alpha values matched. |
| 528 | Connect a persistent Metal drawable | Integrate a 16:9 Metal drawable with idle suspension and PNG export. |
| 529 | Test resource limits and scene switching | Retain one in-flight command and release interactive lease after completion. |
| 530 | Validate moving-camera output on both scenes | Require distinct frames on translation and rotation paths. |
| 531 | Add free-flight translation and speed controls | Free translation, vertical movement and speed buttons validated. |
| 532 | Add mouse look, roll protection and field of view | Drag look, constrained pitch and zoom validated. |
| 533 | Add orbit, focus and reset | Implement pivot orbit, focus and reset. |
| 534 | Add camera bookmarks and recorded pose shortcuts | Nine session bookmarks and 255 pose shortcuts per scene. |
| 535 | Test navigation, input release and pose recovery | Signed navigation self-tests passed before and after invalid libraries. |
| 536 | Freeze paired moving-camera workload | Freeze 12 warmups and 180 measured frames with two runs per configuration. |
| 537 | Measure Room at 1280 × 720 | Room rendered 131.35 and 139.34 FPS offscreen. |
| 538 | Measure Kitchen at 1280 × 720 | Kitchen rendered 133.15 and 111.82 FPS offscreen. |
| 539 | Evaluate pacing and 640 × 360 fallback | 360p completed 129.69–134.26 FPS. Retain as fallback. |
| 540 | Decide default resolution from sustained evidence | Keep 720p for this private build. Timing variability remains open. |
| 541 | Inspect scene detail and coverage at novel poses | Motion inspection found soft glass, granular toy surfaces and background patches. |
| 542 | Test scale and opacity refinement | Fit 330k local splats plus 20k backdrop rows using color, scale and opacity gradients. |
| 543 | Evaluate directional appearance and retention criteria | Linear directional RGB helped sparse observations. Defer adoption pending full-image checks. |
| 544 | Compare refinement against the earlier candidate | The longer fit improved four matched training views. No held-out inference. |
| 545 | Freeze selected private assets and caveats | Pin the 765-step assets independently from all qualified baseline inputs. |
| 546 | Integrate version 0.6 and documentation | Package private arm64 version 0.6 (550) alongside 0.5. |
| 547 | Verify signing, inventory, invalid inputs and recovery | Installed copy passed strict signature, six negatives and clean recovery. |
| 548 | Exercise installed navigation and scene changes | Verify actual drawable presentation and scene identity inside the installed viewer. |
| 549 | Repeat final motion and quality checks | All sampled frames repeated exactly. All 1440 timed frames cleared the 15 FPS frame budget. Tail ratios varied. |
| 550 | Publish review and install private Build/0.6 | Install and document private v0.6. No public release or broader-device qualification. |
