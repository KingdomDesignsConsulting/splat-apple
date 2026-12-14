# Phases 476–484 · Native checkpoint viewer

Apple M4, macOS 26.7.3, Swift 6.4.2. The base was c1bfd2f48340b74a5ee937b274bed76f15063d5c. See [the native source](../../../../../Native/SplatApple/) and its private data boundary. Developer-only arm64 build, local ad hoc signature. The initial sandbox macro compiler failure is preserved. An authorized retry passed strict signature validation. No training or GPU renderer work in these phases.

Private receipts (SHA-256)

- Producer tests 7a259c0f013010b9f5035f166bc7c72a5f6124e882386459df828a2c0619f2e2. Deterministic catalog d970e9b6901f52b304ff9111da4bfe08513f22f702fb80d278a57631d1d30c10. Independent review matched Phase 394 records, checkpoints and pixel identities. Existing output, dangling link and changed model or image rejected.
- Phase 480 build afd4d72ccc51d5ad692a4dac19d2ee1cd650f8a94812ae41b1892cdb23634b59 and display c464aa1a60258dde7bf3cd77b4e134a6a797bf1603c7a72fb5cb68e36e25ae7a independently reviewed. Room train-0138 RGB d0aabe2bc1b7ca0f3809295aa3f0b3fb7e55c0b68a2eb23cf9e4ca20238de372.
- Browser build d0848b5ba181f0a9148f1234fb625ebe81642271d9b9cbacd9ae129f23daf6b1 and display 052f04423cabacb15115f2f0dd8c8bc42fbc38894dec3f3d239c719ba5138456. Five invalid libraries rejected. The specialist observed matching interaction counts via accessibility. Raster checks use the window's AppKit view at 1:1, excluding the display compositor and monitor color profile.

Reproduce from repository root in the pinned local environment with private Phase 394 archives available. Choose unused private paths for LIB and BUILD.

```sh
python -B Native/SplatApple/library.py --out "$LIB"
bash Native/SplatApple/build.sh "$BUILD" "$LIB"
bash Native/SplatApple/smoke.sh "$BUILD"
"$BUILD/Splat Apple.app/Contents/MacOS/SplatApple" --display-test "$BUILD/Library"
```

## Decisions

- 476 · PASS. Fixed the native boundary at two 4,096-row SH0 checkpoints and eight training-camera controls.
- 477 · PASS. Authenticated and exported both models and all eight installed previews.
- 478 · PASS. Validated pinned bytes, SPLATGS2 metadata and 19 tensors through EOF in Swift.
- 479 · PASS. Matched all eight independent decoded RGB hashes.
- 480 · PASS. Presented the Room anchor and matched the 384 × 256 AppKit raster.
- 481 · PASS. Navigated both scenes, four cameras and all eight size presets in SwiftUI.
- 482 · PASS. Verified zoom ×2 and Fit. Drag panning is implemented but has no measured accuracy claim.
- 483 · PASS. Matched both checkpoints and rejected a PNG as a model.
- 484 · PASS. Exported all eight original PNGs and refused overwrites.
