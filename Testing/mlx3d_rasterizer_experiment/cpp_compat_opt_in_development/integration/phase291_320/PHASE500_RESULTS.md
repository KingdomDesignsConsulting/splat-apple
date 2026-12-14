# Phase 500 · Private M4 viewer and export qualification

## Build and failure recovery

Follow [500](PHASE500_CONTRACT.md) and [native commands](../../../../../Native/SplatApple/README.md). Produce the original two-model catalog in a new directory, build with a separate destination and run smoke.sh. The first sandboxed compilation could not use the macro server. Preserve that directory. The authorized build in another fresh destination reproduced the original arm64 executable and passed ad hoc signature and inventory checks (three bundle files, eleven private library files). All eight recorded frames verified. Corrupt checkpoint, frame and catalog, missing frame and linked checkpoint were rejected. The clean catalog passed again.

SHA-256
- Executable `96fd70e529d8c6c4419c3c636552a0b0a208dd45ee4b3a7cd67af4546268edc8`
- Catalog `d970e9b6901f52b304ff9111da4bfe08513f22f702fb80d278a57631d1d30c10`
- Build and smoke log `eff937f288b3c023a80db1feaeb543187e85844943b5d223cbcc2e6ca623493f`
- Clean inventory log `62581ba1c5e4a1246b98208e24dc13db55d90348909a19cd241858e9315a675a`
- Room preflight `1eb29d91c093dfa053e86f444bf079dfe4815016ac15c6e6f9407a41cf3a7775`
- Kitchen preflight `ba0bdb34f655eb4dad712c72bd90ccac5c5e49a837191c896374a57804f4ff04`

## Separate export

Use verify_phase475g_ply.py --report ORIGINAL --report-sha256 473de85722ae162a03f43c6536b46b45739f41c43dabed7ff017cba0594e080f --export NEW --create --out AUDIT.json. The [491](PHASE491_RESULTS.md) recovery control matches the model, descriptor and decoded RGB. The independent verifier checked all 19 checkpoint tensors and 4,096 × 17 exported values at step 255. The 278,942-byte PLY reproduced `40558b24306635627b956fb275a38ea622e0a78c185e735982f1d87f33c4c7ec`. Single-byte modifications to separate copies of the model and preview descriptor each caused the public exporter to exit 1 for SHA mismatch without writing an export. Originals retained. Audit `f3bf132f33352b928751297ffdf02db68eed8c5f26df621aaac6204ee206777e`, rejection receipt `3b3636a7e345fa375b4249d9e2f784f9cf65c18f7e070bb1cce3a20f4c9f194c`. Neither the 255-view recovery nor the 6,144-point experiment was added to the viewer.

## Installed rendering

Tested scope only. Apple M4, macOS 26.7.3 arm64, Python 3.13.15, prepared workflow 0.5.0.dev390, MLX and mlx-metal 0.32.4, NumPy 2.4.2, Pillow 13.0.0 and pip 26.2.1. Matched 102 source identities and 27 dynamic library entries. Dependency audit `158823c290799eb65eab8ccf6c4ff41db4947db2efa395aa4dc9632cff14f591`.

Run --display-test on the clean library in a quiet slot. All eight AppKit 1:1 rasters, exports and no-overwrite checks passed. Log `809f228697652977978353764029a39ce676f68b22f3812e7b16f8e09dc64170`. For room-0 and kitchen-0 separately use --preflight then --render in fresh private paths after independent review. Separate guarded launches with a five-second minimum yield reproduced the 486 and 487 PNGs, decoded RGB, float frames, interaction counts and AppKit rasters. Each lease closed. The unchanged bridge still identifies itself as 485.

### room case 0 · step 241 · 147598 interactions

- receipt `1c3f9c3ae4e20408416a4c006982c52f59c114d23d84e00da241327e0b41449f`
- supervisor `d5ddb67d55147c7394ff6f291ed3153f82c7fdd3a4fba404f0ee0d2f8c9dc8b5`
- frame_sha256 `ea1cd465e944953390186272e0908f98a631dc7397d23602920ceb0d34b5f108`
- png_sha256 `e91db8fb7c07a3e49f65943551aa7d04904b3cabfd9c09303df6904731997422`
- decoded_sha256 `d0aabe2bc1b7ca0f3809295aa3f0b3fb7e55c0b68a2eb23cf9e4ca20238de372`

### kitchen case 0 · step 600 · 647594 interactions

- receipt `582acdba15815de4492273a063d3d833ce052de1428d1b500d89af661cf7e56c`
- supervisor `69819af7419cea327c579e1e9cabeb1131ceaf260770fba63e81ed35af7eda4a`
- frame_sha256 `2fdf5bbd3eb195470a67fabcba5eb2ddfffed93d12abf21468ddb662ee527479`
- png_sha256 `ad11b14182e69a95beaee2bd08927ba686bfe097e9449ced5101201f9bed7c01`
- decoded_sha256 `535d85cb4895f23629a26021ded8db157c74ddc99a092b4a2f4c86cb76944099`

## Local testing copy

The original Swift 6.4.2 qualification build remains 0.1.0 (476). After closure, copy the signed app and adjacent library to a private Build/0.5 directory. Change only CFBundleShortVersionString to 0.5 and CFBundleVersion to 500 in the copied plist, re-sign ad hoc without a timestamp and regenerate the local checksum manifest. Versioned executable SHA-256 7043bba5a180c21bfbe3cb1adc0ffe584172e857de7162286408957fc5133d5f. Clean verification, five negative fixtures and all eight display checks repeated on this copy. Signature-stripped copies matched c92c4af2d2c8b9cab1eaf2aabde32bcd0c9c6926ee76b20baa4e158495260a22. Display log 00ac1759e54b8e333b0fff6f51066853ee8dc544a008ed53eced9e5e3753c3ee. Live bridge measurements above belong to the original build. The macOS 14 deployment target is not a hardware qualification claim.

The interactive viewer browses recorded views. General import, unrestricted cameras, new checkpoint enrollment, distribution signing and notarization remain outside this result. No binaries or private assets published.

Next proposed work is a training-only search for broader landmark coverage near Room rank 300. Freeze the candidate construction and use an independent map audit before repeating the unchanged support screen. Keep development scoring blocked until geometry and all 15 poses pass. Leave all 41 final roles sealed. Triangle Splatting may use the GPU between guarded runs. Keep timed qualification exclusive. Broader hardware work (451–460) stays last. Announce each phase when it starts. Release and default decisions remain with the owner.

## Decisions

- 500 · PASS · PRIVATE M4. Preserve both controls and all sealed roles. No distribution, default changes or promotion.
