# Proposed non-M4 installed-workflow portability gate

**Status:** Design draft. Existing native qualification covers Apple M4 on macOS 26 arm64 with CPython 3.13. No other SoC has been admitted or tested under this gate. [Installed compact-loss baseline](PHASE390_INSTALLED_COMPACT_LOSS_RESULTS.md) · [M4 renderer coverage](PHASE394_RENDERER_COVERAGE_RESULTS.md)

## Smallest useful scope

Select one available non-M4 arm64 Apple Silicon configuration with macOS 26 and CPython 3.13, compatible with the existing private wheel tag. Record the specific SoC, memory capacity, OS build, interpreter and dependency inventory before any GPU dispatch. Reuse the Phase 390 wheel at SHA-256 `6fa7a8977aaa3ad05429035eaf1902ff03698c0e254061d59b1af71f1ec3b580` and the existing Room v4 descriptor, prepared store and authenticated step-237 prefix. Keep all fixture bytes and results private. No new image preparation, development or final reads, or transfer to another host is implied by this proposal.

Reuse the Phase 383/385 late Room window because four updates cover the step-238 directional case and the step-240 population edit. Phase 390 already matched the archived v4 outputs at steps 238–241. Keep the same Room recipe, normalized cameras, sampler, optimizer, loss, renderer, lease and caps. This gate measures installed continuation, cold recovery, export and preview on the one tested configuration. It makes no fresh initialization, broader resolution, quality or speed claim. [Late Room window](PHASE383_PROJECTION_QUALIFICATION_RESULTS.md) · [Installed late-window replay](PHASE384_385_OVERNIGHT_RESULTS.md)

| Test | Minimum work | Required evidence |
| --- | --- | --- |
| CPU preflight | Install the fixed package and offline dependencies in an isolated Python environment. Validate the Room trainer, step-237 prefix and the archived preview descriptor. | Exact wheel, role split, source and asset hashes. Record import origin. Validate all 251 prepared training targets. Confirm a wrong digest refuses without publication and the compact entry refuses native work without an inherited lease. |
| Uninterrupted continuation | From step 237, update four times through step 241 in one admitted installed process. | Exact camera schedule, directional sample at 238, real edit at 240, finite loss/RGB/gradients, complete checkpoint and all 19 tensors. |
| Cold recovery | In a separate installed process, run step 237→239 and publish. In a fresh third process, resume at 239 and run through 241. | Step-241 checkpoint bytes and all 19 tensors equal the same-device uninterrupted endpoint. Match work and edit traces, sampled outputs, preview descriptor and authentication receipts. |
| CPU export and native preview | Export the resumed checkpoint to PLY on CPU. Render the fixed Room native raster from the resumed checkpoint under a fourth GPU admission. | Independently decode all five SH0 fields. Verify preview descriptor, float RGB, decoded RGB, published PNG and actual interactions. Compare exact hashes with the known M4 endpoint before claiming cross-device bitwise portability. |

## Numerical and resource disposition

Require exact same-device uninterrupted and cold-endpoint parity, decoded PLY parameter parity, the same role and edit invariants, and valid finite and bounded outputs. Compare step-241 checkpoint and all 19 tensor digests, available step-output signatures, and the historical preview digests with the Phase 380/390 M4 reference. Cross-device bitwise qualification requires all these checks. Any difference remains an open cross-device numerical gate. Preserve the earliest divergence and collect same-host repeatability; freeze a separate tolerance protocol before making a portability claim based on numerical agreement weaker than bitwise parity.

Require the existing single-worker lease, two admitted GPU readings ≤15% at least two seconds apart, ≥20% free system memory, thermal safeguards, 6 GiB MLX cache setting, 13 GiB live-plus-cache ceiling and two-million interaction and replay bounds. Verify the host exposes the expected utilization and memory signals before scheduling and stop if those readbacks are unavailable. The hardware selector identifies evidence scope. It must never substitute for native admission.

## Reuse and future harness work

The leaf package can be evaluated without admitting a GPU on a supported arm64 macOS 26/CPython 3.13 installation. Once an isolated environment is installed, its existing CPU commands are:

```sh
"$venv/bin/python" -I -m pip check
"$venv/bin/python" -I -m mlx_gs.prepared_train_compact_loss \
  --descriptor "$room_descriptor" --descriptor-sha256 "$room_descriptor_sha256" \
  --prepared "$room_store" --resume "$step237" --resume-sha256 "$step237_sha256" --validate-only
"$venv/bin/python" -I -m mlx_gs.preview_checkpoint \
  --descriptor "$archived_preview_descriptor" --descriptor-sha256 "$archived_preview_sha256" \
  --checkpoint "$archived_step241" --validate-only
"$venv/bin/python" -I -m mlx_gs.export_checkpoint_ply \
  --descriptor "$archived_preview_descriptor" --descriptor-sha256 "$archived_preview_sha256" \
  --checkpoint "$archived_step241" --out "$fresh_export"
```

The validation commands select the existing CPU branches. The CPU export can also audit a previously authenticated checkpoint. The archived prefix SHA-256 is `03be89e0b5b31e8d54a58ec960f3a0570552d45ac6f669e9cff3f2fd310e4c25`. The Room descriptor SHA-256 is `5fb3d5fe6590a05533ca34b37360b30af90a6a83ab025338a200486955348633`. [CPU validation and package reference](PHASE390_INSTALLED_COMPACT_LOSS_CONTRACT.md)

A future native harness needs a separate explicit target-host attestation and campaign, preserving the existing M4 replay commands. The current Phase 390 and Phase 394 parent runners require `machdep.cpu.brand_string == "Apple M4"`. The Phase 385 exact preview check and Phase 394 observer require the runtime device string `Apple M4`, and the shared campaign interface uses `--attest-m4`. Bind the future worker and MLX device assertions to the independently attested target host while preserving the Darwin arm64 and resource gates. Reuse the isolated package launch and origin inventory checks. The installed compact-loss leaf already requires the live inherited lease for training, and the preview leaf requires Darwin arm64 for rendering. Treat native preview as a leased worker. [Phase 390 supervisor](../run_phase390_installed_compact_loss.py) · [M4 preview observer](phase394_observe_renderer.py)

The existing wheel is tagged `macosx_26_0_arm64`, and the offline installer also checks macOS major 26 and CPython 3.13. Older macOS or a different supported dependency profile needs a separate packaging gate. The first success qualifies only the recorded device, OS, environment and frozen Room workload.
