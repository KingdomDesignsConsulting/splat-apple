# Interactive Room and Kitchen · private 0.6

## Reconstruction and renderer audit

Follow [the plan](PLAN.md). This work is separate from the dev414 package, original dev390 renderer and v0.5 library. All fits use only pre-existing authenticated training maps and prepared training pixels. The 496 geometry rejection stands. Room development scoring remains blocked. No final roles were opened.

The four original previews showed 13.33–18.27 dB native training PSNR. Room had mean absolute differences at 16-pixel boundaries 10.285× and 4.275× those between boundaries, versus about 1× in the training targets. For Room, 758 and 577 projections hit the legacy 1,000-pixel cap. Of these, 171 and 166 had above-threshold opacity on an omitted neighboring strip before occlusion. These witnesses identify a support mismatch. They do not assign all blur to one source. The original solver and cap remain unchanged.

The viewer uses an independent perspective projection, 0.3 pixel² bias, back-to-front source-over blending, 3.33σ footprint and 1/255 alpha threshold. The 128-pixel half-extent cap and 48M projected bounding-box budget can cut off support in close-ups. Finite differences agreed within 3e-9 for the small CPU projection and composite tests. Derivative tests on the separate CPU learner agreed within 7e-8 in the tested settings. Native synthetic rendering changed only 25 of 6,912 reference RGB bytes by one level each. Mean absolute error 0.00362 on an 8-bit scale. The synthetic test covers this viewer, not equivalence to all training kernels.

## Training route

Start with audited 475F Room and 329 Kitchen. Match normalized world-to-camera transforms and intrinsics exactly to the prepared stores and preserve zero-based pixel centers. Use 76,919 and 181,092 registered landmarks, respectively. Estimate local covariance with twelve neighbors. Robustly estimate colors on observed tracks. Triangulate local surfaces with bounded depth changes and require depth, parallax and color agreement in two additional cameras. At seed 20402, limit each scene to 350,000 rows. Adding detail alone regressed Kitchen, so the initial dense pair was rejected.

The refinement pass limits large weak footprints, replaces 20,000 of the gap proposals with a trainable low-frequency shell and learns color, opacity and footprint scale from training residuals. The shell fills background regions and cannot recover unseen geometry. No claim of full end-to-end position training. Compare the four matched training views on a 640 × 360 center crop, with bilinear resampling at pixel centers. Confirm exact target identity before comparison. Small samples guide this private build only. No generalization or convergence claim.

| CPU candidate | Room A | Room B | Kitchen A | Kitchen B |
|---|---:|---:|---:|---:|
| 0.5 matched PSNR (dB) | 14.17 | 13.75 | 18.35 | 18.67 |
| Raw landmarks | 12.90 | 12.84 | 12.60 | 12.91 |
| Color fit | 13.02 | 13.00 | 13.12 | 13.41 |
| Densified | 12.99 | 13.94 | 13.10 | 13.38 |
| 255 steps at width 256 | 24.70 | 23.10 | 20.81 | 20.59 |
| 765 steps at width 384 | 25.09 | 25.22 | 22.56 | 20.92 |

Final CPU SSIM in the same order was 0.871, 0.795, 0.636 and 0.518. A separate readback using SciPy agreed within 1e-9. Both the training budget and input width changed between refinement runs, so their separate effects remain unknown. All four are training views. A 0.1–0.35 near-plane sweep failed to explain the foreground smearing. Bounding scale and fitting color, opacity and footprint improved the result. Expect lower fidelity around reflections, discontinuities, objects without sufficient observations and the background. The model has 330,000 local splats plus 20,000 backdrop splats. An unbroken image does not imply complete 3D coverage.

## Native path

The app pins two private binary arrays and two camera manifests. Each 64-byte row holds float32 XYZ, RGB with opacity, and the six independent entries of a symmetric positive definite covariance with padding. Camera axes are world-space right, down, forward. Preserve horizontal coverage when cropping to 16:9. Swift projects and stably sorts visible splats by depth using reused buffers. Metal consumes instanced quads with continuous elliptical falloff. The viewport redraws on motion and gives up the advisory lease after every completion. The two mechanisms for movement are a free camera and an orbit pivot. Bookmarks are local to the scene session.

One GPU command buffer at a time. Interactive use is separate from qualification. For timed tests require the Phase 140 lease, Phase 412 exclusions and two readings at or below 15% separated by at least 2.1 s. Yield at least five seconds between launches. Use the M4 host, 20% free-memory floor, thermal checks, 13 GiB cap and 240-second child timeout. On contention retain attempts and release before retry. Do not use the viewer while timing other workloads.

## Directional color

A separate experiment fit constant versus linear view-direction RGB to observed landmark samples from 204 training cameras and compared the other 51 training cameras. Geometry and tracks used the full training set. Require at least six fitted observations. Room evaluated 86,004 samples, omitted 43,689 and improved pooled sample PSNR by 0.919 dB, winning 50/51 cameras. Kitchen evaluated 122,274, omitted 118,502 and improved by 3.462 dB, winning 51/51. Directional color merits a full image trial, especially in Kitchen. Keep the tested constant-color asset in this build. These are sparse training observations, not development frames.

## Motion

Two fresh launches per scene and resolution in the order shown. A moving 180-frame loop with 12 additional warmups times encode through GPU completion. GPU throughput omits presentation, file writes and interaction handling. Misses count frames longer than 66.67 ms. Min scale is the lowest multiplier on the bounding rectangle half-extents to contain projected work, not a dynamic change in output resolution.

| Scene | Width | FPS | Median ms | p95 | p99 | Worst | Misses | Min scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| room | 1280 | 131.354 | 7.238 | 9.275 | 10.368 | 14.168 | 0 | 0.549 |
| kitchen | 1280 | 133.154 | 7.272 | 9.409 | 9.735 | 12.373 | 0 | 0.619 |
| room | 640 | 134.263 | 7.351 | 8.159 | 8.905 | 11.200 | 0 | 0.941 |
| kitchen | 640 | 129.694 | 7.544 | 8.588 | 10.868 | 14.900 | 0 | 0.984 |
| kitchen | 640 | 132.985 | 7.488 | 7.875 | 8.313 | 10.108 | 0 | 0.984 |
| room | 640 | 131.999 | 7.393 | 8.490 | 11.352 | 14.570 | 0 | 0.941 |
| kitchen | 1280 | 111.824 | 9.143 | 11.150 | 13.727 | 15.570 | 0 | 0.619 |
| room | 1280 | 139.344 | 7.098 | 7.605 | 9.054 | 10.132 | 0 | 0.549 |

Peak Metal allocation 41369600 bytes. Highest process resident peak 116834304 bytes. All workers closed. These are short paths around a training pose. Timing a fixed path does not qualify arbitrary trajectories or long thermal sessions. [All timing samples and frame digests](Motion.json).

## Actual 720p display

| Run | Scene | Presented / requested | FPS | p95 interval in ms | Longest in ms |
|---|---|---|---:|---:|---:|
| Staging | room | 119 / 120 | 29.71 | 40.01 | 53.35 |
| Staging | kitchen | 120 / 120 | 29.76 | 41.35 | 53.35 |
| Installed | room | 119 / 120 | 29.76 | 40.01 | 53.35 |
| Installed | kitchen | 120 / 120 | 29.80 | 53.35 | 53.35 |

Each UI run rotated the camera, changed scenes and returned to Room at 360p. Presentation intervals are between actually shown frames. Use the full wall clock including dropped slots for FPS. No display percentile guarantee. The initial staging window yielded without a launch. The measurement file retains any further contention. The four 360p native anchor scores agree with the CPU comparison to displayed precision. Room boundary ratios measured 0.997 and 0.979, Kitchen 1.034 and 1.002.


### Follow-up on display failures

- The first installed tour exited 3 before publishing presentation timestamps. The diagnostic did not distinguish which startup invariant failed. Retained controller 882e6beed90097305eeca594453f35c00a2c70683a4da67440bdec728da00393. Reassert drawable dimensions after layout, verify actual scene and retain diagnostics.
- Staging with ad8bd5df then exited 2 at the timestamp check. Its controller 30488f699344f75960d87c965dcbe9e6b68b2d761b69f18e44b33e8739cdf439 cannot determine the offending slot. Do not infer a count. The earlier controller required positive timestamps for every slot and did not preserve invalid values.
- At 34b9cd7f the viewer schedules at most 30 Hz. Keep every requested slot and count zero presentation timestamps as missed. Measure the number of positive presentations divided by elapsed time from first submission through the last completion or presentation callback. Require positive values to be ordered and bounded and both scenes to reach 15 FPS. The revised telemetry was tested with positive, drop and rejection cases. This checks the owner’s displayed FPS target. Report any dropped slots separately. The benchmark engine, motion code, navigation and models remain identical to the earlier offscreen build. Its executable was 2891cfe133d86a488380c131df1faebd08b608683c2d40db97dc92eefed21805.
- In the offscreen sequence, worker seven initially closed after a busy window without executing a child (745c53f092e4a2653796d2e30b401d0c4a0b15dc3a2305f5fe584ce27d794bc0). After release the fresh attempt passed. All six saved frames per configuration matched the corresponding repeated hashes. None of the measured offscreen frames exceeded 66.67 ms, but p99 ratios exceeded 1.10 in every pair and the Kitchen 720p median ratio was 1.257. No stable speed or speedup claim.

Across the 330,000 preserved local positions, the median opacity changed from 0.85 to 0.677 in Room and 0.377 in Kitchen. The 99th percentile of the largest coordinate-axis standard deviation went from 0.0201 to 0.0110 in Room and from 0.0220 to 0.0090 in Kitchen, in normalized scene units. Inspecting the M4 quarter-path frames at 720p confirmed visible seating and rug detail, some soft or translucent table edges, granular toy surfaces and rectangular transitions in background regions. These artifacts remain an explicit limitation. The old seam test and the new support bounds are distinct.

## Packaging

Swift 6.4.2, SDK 27.2. The local arm64 bundle uses only system dependencies. The executable verified the entire library and exercised navigation across 255 cameras per scene. Six negative tests on disposable copies covered missing, corrupted, extended, linked, swapped and malformed camera inputs. The clean copy passed again. Both versions remain private and separate. Local signing does not confer notarization or distribution approval. No release, rasterizer replacement in the qualified Python workflow, or hardware expansion.

Installed file SHA-256

```
aaef1a110686ac0178155d11a22ade9ce9cfd0ecc977b19ef207f5a78008c8ca  Splat Apple.app/Contents/MacOS/SplatApple
7bef849840bdf3bc33c95880e2fd134dceb576776190a82229a39b1ad9290854  Splat Apple.app/Contents/Info.plist
1df6d21dc1d114cef69efa09dad4b217378dfbbb9603487c8ce231857c93c3b3  Library/kitchen.bin
cbfd073016ca963924911f24059eab66a0f98c8890b2d9fbada03b7602672f52  Library/kitchen.json
a16791d3c9e5ba0f0786b4a3d39a89e3c9acfcf0aa2f78de92b8a49c58e7896b  Library/room.bin
2405415aa9274f1e7226bb374a83ca4b48544f56bb3856cf2f010a2e263e6678  Library/room.json
```

## Evidence fingerprints

SHA-256, private originals retained. Each refinement includes both scenes. The previous viewer is unchanged. The first synthetic CPU preflight encountered sandbox sysctl denial (b9ed9cdead8e19866495466b13e1b8ecadc266c1196ef9d1667a16ddea6da0cb). The successful preflight ran with native permissions.

| Evidence | SHA-256 |
|---|---|
| Baseline | db3b44f6224a5c49fc2333e5f3b43dbe4214d9cef0444fb2f059129624725b3a |
| CPU reference | 450288103e92944463a8285892d85289c4e5806e70eb891444abd311beb948bd |
| Synthetic preflight | c788183b8d5a6652bd159afa996ad88f87c33c9ed042b228e3db8630c456b76b |
| Synthetic GPU | 4a2063cc98700bef63d24fe45f457b52e3978fd17df2fee0b173ebc895f87a2d |
| Independent comparison | 7892b2e97326421c3b6fb4d238e407a7e41127d55cf5a1e23a13607c46629969 |
| Raw | c627c473fbe6581ef5efc4a2ac8081fa567aa9a8aedcd9ed2fab91404beab9c8 |
| Robust color | 23507f0e67fe78828b751dfd83bfcd972fd5235f3d04466a28da52ea7b918103 |
| Dense | 9dd4338029586a05d445dbacfed2dd28c36ad5d824abb88b6da9b633b2e540f6 |
| Ablation | 79c3aef50815ba35e435d6ea7a336c6b1a679ec0a05e7312757b2261f68c9e54 |
| Short refinement | 26fa2b72f2a91b33fac29a3c389674092775b1d8dea3ccb8304bc09510b6d940 |
| Selected refinement | c2c4b9fc9151e8c5f08fc5c95628c344d48b2878e2746b67520daab4ba1287c5 |
| Selected scores | e05ef5b6f24eb68b6a07a3ea054c78659f5a4db98e29cb2df4d097c692146022 |
| Independent CPU scoring | f8866bd090a43f75d8ef2377a043b1b52ae9d410e8d205cc0c22ab0c685aca3f |
| 765-step build verification | 09226ada958f5dbd6fdf13660fe1705d29c222ebfe729b326fdb3a70de80c687 |
| Sequence preflight | 6570c4f642e1dbc08d8c29ccb3becbc3bcef9046e1312c5c28e2a8915bb54a2b |
| Sequence | 5c63751a95f9a7a4297a853e6a6ab3d68b363cedb2f6dfaec579c0b67c5deeff |
| Sequence review | 8ccb6175647b198c03382be0470f6b8039f6e5a1f6a3951370eb54ac64bab475 |
| Native 360p anchor scoring | 7c78d8d06b7376524c1a149a6b68246dcbeb1ad220071f37941ac8ddb305bfbd |
| Direction diagnostic | e77cfb6acb231d033d3c92b3e452412784cdf8028276a85d1c841e4ac2bbf9fb |
| Initial installation | e4eda203c34ced3474bfc7001cc03fcbab4f7624589085df307ec98791d60c89 |
| First display preflight | 985be6acd4a7f9a33856b6a5207fb1f5418ce9a8f32aeada01d2868466b04ef2 |
| Second staging verification | b977edae8c62da553a46c492d45e169871ad6e32e1e38161f95c73eb71921afe |
| 30 Hz staging verification | ac49ce58cc1350034d5735a552f7933f5bb658dd4d66a1776061cd698eef5557 |
| 30 Hz tour preflight | 8b88d85b09981b89298b7f2d86fad6c62a4a841e9f2bb85dd29ed9b90405ca8c |
| Staging tour | 3d1b00a6753695e537bf054e135f9ab46f9371c5c8014899a46920830d9320e7 |
| Installed final checks | bbb061241ab9a641aadd5b6dc5cea731fb6f263187a7d547296ea59762c20a2f |
| Installed final preflight | a98c45e3595aa0af5c315e3eecd5423c79b1b6299153a8d3775f5b3267058527 |
| Installed tour | f996761dfb39a4e7ab3d770b28c8b514db2567fa76a1eaf187187868af8a68fe |

## Reproduction and boundaries

Use the pinned M4 environment and the experiment branch at the source revisions in the [decision ledger](../../Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/ADAPTIVE_TRAINING_DECISION_LEDGER.json). Swift 6.4.2 with macOS SDK 27.2, tested on macOS 26.7.3 arm64. macOS 14 is the compilation minimum. Runtime shaders use Metal. No Python process is needed to fly. The test scripts require the archived inputs and the existing Python 3.13.15 splat_apple environment. Run from experiment root with -B, one BLAS thread and new private output paths each time.

1. Under Native/Flight, use diagnose.py --library V05_LIBRARY --out NEW.json and reference.py --fixture NEW_DIR --out NEW.json. Compile and run test_learn.py as specified in its source.
2. Run fit.py --stage raw, color and dense separately with --out NEW_DIR. Verify each report pin. The evaluation scripts bind historical private receipt names and hashes. For independent reproductions review regenerated identities and bind them in a new experiment. Never overwrite a prior input. Use ablate.py with the previous library and fresh output. The 255-step refine run used ab7d56dd. The longer run used ef2f872f. Run refine.py --steps 765 --width 384 --library V05_LIBRARY --out NEW_DIR.
3. Use check.py to produce Pins.swift against the reviewed report. Run bash Native/Flight/build.sh ASSET_DIR NEW_BUILD PINS_FILE. Verify the executable, both libraries, --verify and --navigation-test. Exercise disposable negative copies with check.py.
4. Use guard.py --cpu to bind the synthetic fixture, build and executable. After independent review run --synthetic under the signed guard. Verify with reference.py --verify. Use tourguard.py --sequence and --tour separately with the same preflight and approval procedure. See their command headers. Both require an exclusive M4 slot and a unique output directory. Recheck hashes and lease closure after each launch. The synthetic pixel comparison precedes UI integration and uses the same frozen Engine.swift.
5. Keep the signed bundle, adjacent Library and checksums together in an ignored private version folder. Do not publish the app, assets, private renders, camera transforms or training targets.
