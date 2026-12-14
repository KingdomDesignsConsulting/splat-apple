# Splat Apple for macOS

This experimental M4 checkpoint viewer consumes a private, authenticated library. It is a local research tool. No model, preview, raw image, test output or Python environment ships with the source.

## Trust boundary

The producer reads the archived Phase 394 installed renderer controls, using the Phase 436 verification helpers. It writes a new directory containing two SPLATGS2 checkpoints, eight training-camera PNGs and a deterministic catalog. Case indices follow Phase 394. The selected first control is Room case 0, train-0138, 384 × 256, step 241. Its canonical camera descriptor hashes to `ec2704da71e8cbc6aa1638115a15b74242cdd00335e24be7307696ca356de8bf`. The older, differently serialized Phase 390 descriptor must not replace it.

The Swift reader pins the catalog digest in source and accepts only the matching checkpoint and frame bytes. A successful preview authenticates a recorded output of the corrected renderer. Viewing these records makes no new inference about rendering performance, held-out views or model quality.

The application is separate from the dev414 package and the Phase 390 renderer. Keep the original evidence immutable. Never distribute the adjacent Library folder.

## Open the local viewer

Keep `Splat Apple.app` beside the exported `Library` directory. Choose Room or Kitchen, select a training camera, then select its resolution. Use Command and the equals or minus key to zoom, drag to pan, and press Command-0 to fit. Command-O verifies an existing copy of one of the two known models. Command-S saves the selected original PNG to a new file. The app rejects changes to the library on next launch. It keeps verified bytes in memory for the current session.

## Rebuild and verify

Run from the experiment repository root with the original private archives, the pinned splat_apple Python environment and Xcode available. Use new private paths for LIB and BUILD. The current build targets arm64 macOS 14 or later. Qualification covers only the recorded M4 host.

```sh
python -B Native/SplatApple/library.py --out "$LIB"
bash Native/SplatApple/build.sh "$BUILD" "$LIB"
bash Native/SplatApple/smoke.sh "$BUILD"
APP="$BUILD/Splat Apple.app/Contents/MacOS/SplatApple"
"$APP" --display-test "$BUILD/Library"
```

## Guarded developer commands

Use a trusted experiment checkout verified against the published source manifest. The command pins the bridge file. Its Python dependencies and the installed environment also require independent verification. The app uses the local Homebrew Miniconda splat_apple interpreter. Run from repository root and preserve the private evidence directory for each invocation. Supply unique, nonexistent paths under an existing private parent.

```sh
"$APP" --preflight room-0 "$PREFLIGHT_DIR"
# Only after source review, M4 authorization and allocation of the single GPU queue
"$APP" --render room-0 "$RUN_DIR"
```

The second command waits for one supervised installed render, verifies the returned training-camera PNG, presents a temporary AppKit window and checks the view raster at 1:1. It exits after verification. The interactive library remains unchanged. Never reuse an output directory. On failure inspect the private launcher log and any supervisor report before another attempt. No cached frame can satisfy this command.
