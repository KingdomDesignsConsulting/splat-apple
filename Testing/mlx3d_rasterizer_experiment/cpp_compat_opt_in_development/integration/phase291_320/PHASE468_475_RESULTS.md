# Phases 468–475 · M4 recovery, export and native display

## Scope

Continue from [preparation and CPU verification](PHASE461_467_RESULTS.md). The [native M4 checks](PHASE490_CLOSURE_RESULTS.md) supply the independent comparison. The original rejected map coverage and earlier busy attempts remain unchanged. This is a reproducible research workflow on this Apple M4, with an existing sparse map and trained starting geometry. It does not establish reconstruction from arbitrary new photographs or deployment readiness.

## Native run

Supervisor SHA-256 c0223433fcac0d49ddd599afd4574bcaa46b207362640d6b6348a286927ee505, launch log 4ae373dfc3e69ab709217211a67e613e37214fb750fdb83538a9a9e6bc5f5be6. Independent review matched all 100 sources, pinned wheels, four fresh workers and four separate instrumented child processes. The guard deferred on 92% and 94% utilization. All eight qualifying readings were 0%. Minimum free memory was 60% at admission and 57% in the children. All 486 allocator observations stayed within bounds, with peak sampled active plus cache of 2,245,810,057 bytes. Owner closed after the last worker. No timing claim.

The prefix, resumed process and preview emitted runpy RuntimeWarning messages about previously imported modules. The observer loads the modules before invoking their command entry points. Preserve their stderr logs. All four children were instrumented. Compare a clean launch before relying on this orchestration for distribution.

The uninterrupted reference and cold path applied 482 total updates with identical exposure and edit sequences. The reference used 52 directional updates. Edits at steps 120 and 240 maintained 4,096 rows. Prefix SHA-256 842a771a978496fc7ee0bca9d04a206477b16eb7a09da0eadec0293286d2d4b9. Recovery matched all 19 tensors and the entire model f229bbb909e871aeb52d88e26f44eb57693bac8f87a21772f41330a425f15518. The training preview descriptor uses the original serialization 704c738c, semantically equal to Phase 486 canonical ec2704da. The 384 × 256 preview of train-0138 matched all 147,598 interactions and float, PNG and decoded RGB hashes.

## Export and display

The CPU export contains 4,096 binary little-endian vertices and 17 float32 columns. All five raw parameter groups and the zero normal fields matched independently. PLY SHA-256 a2c8692f10792a0d61e85add4a8320a89ad8b4a3712ab7c237483a71496d07dc (278,942 bytes). Audit 70e7b5fe81480d37c1b0891ad55a9e1aafb2598f09b37170453db02c236db379. Staging receipt a9bf1d7d8982f3db4abc34609b72494c6559bad58c8d852d0d7507503c9462ad. The staged library takes room.splat and room-0.png from the fresh recovery and preview. The other nine files remain authenticated archive copies.

## Reproduction

Follow the [preparation commands](PHASE461_467_RESULTS.md), review the new preflight and allocate the exclusive M4 queue. Use a fresh private JSON path for RUN. Preserve the existing GPU, replay, memory and thermal limits. The qualified operator used the pinned splat_apple environment.

```sh
python -B "$D/run_phase468_room_reconstruction.py" --attest-m4 --out "$RUN"
```

The audit programs deliberately pin the original private reports. REPORT is the reviewed Phase 468 supervisor and RENDER the reviewed Phase 486 render.json. BASE is the original signed app's adjacent Library. APP is the executable in Contents/MacOS. Choose unused paths for PLY and STAGED.

```sh
python -B "$D/export_phase472_room.py" --report "$REPORT" --out "$PLY"
python -B "$D/stage_phase473_viewer.py" --report "$REPORT" --render "$RENDER" --library "$BASE" --out "$STAGED"
"$APP" --verify "$STAGED"
"$APP" --display-test "$STAGED"
```

New runs have distinct supervisor digests. Independently authenticate each new manifest, worker, admission and output before binding a new audit revision. To reproduce the export directly from a new verified recovery, use the existing public CPU command with a new output path.

```sh
RECOVERED="${RUN%.json}_artifacts/real_directional-room_4096x384x256_2_to-241.private"
python -B -m mlx_gs.export_checkpoint_ply --descriptor "$RECOVERED/preview.json" \
  --descriptor-sha256 704c738cf5b2007d1136ff482ecfff77775a92323caf9531b1ba4e470ab45ea6 \
  --checkpoint "$RECOVERED/model.splat" --out "$NEW_PLY"
```

Six staging negatives rejected changed fresh inputs, altered receipts and existing output. Negative log b74f3f74a1bc55596157db7c4399cf9eb231df0f26c503bc847c4d4ac14ac72b. Final signed viewer display log 809f228697652977978353764029a39ce676f68b22f3812e7b16f8e09dc64170. The local ad hoc build and private library stay outside Git. Activity Monitor visibility restored.

Phase 491 starts production readiness. First isolate the observer imports that caused Python module reload warnings and compare against the qualified checkpoint and pixels. Continue through 500+ before broader hardware qualification (451–460). Announce each phase when it starts. The owner retains release and default decisions.

## Decisions

- 468 · PASS. Uninterrupted 241-step reference matched Phase 380.
- 469 · PASS. Independent prefix stopped at step 239.
- 470 · PASS. Cold resume through the second edit recovered the entire checkpoint.
- 471 · PASS. Resource and trace verification passed for all four instrumented processes.
- 472 · PASS. All 17 PLY columns matched across 4,096 rows.
- 473 · PASS. Fresh preview matched the native Room control and archive.
- 474 · PASS. Signed viewer verified the staged library, eight view rasters and original exports.
- 475 · PASS. The registered Room workflow rebuilt 251 training images twice, verified poses against the existing sparse map and started from qualified step-121 geometry with fresh optimizer state. Recovery from step 239 reproduced step 241 exactly across 19 tensors, PLY and preview. Original map coverage remains 251/255. No held-out images were read.
