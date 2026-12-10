# Phase 369 experimental directional backend restart

The fresh input is derived from the authenticated corrected Kitchen checkpoint at step 600 and its prepared training cameras. Copy the five parameter arrays in their original row order, initialize fresh optimizer state and stable IDs, and use seed 36901. The cyclic exposure is first camera train-0049, then train-0000. Phase 364 measured exactly one eligible row on train-0049, with checkpoint row 713 and original ID 880. Train-0000 is the lowest-index train camera with zero eligible rows. The prepared target bytes come from two authenticated RGB8 slots in the original training store. The preparation opens only those two targets and records the camera and source hashes.

The ordinary packer and CPU training CLI accepted the distinct version-4 descriptor, `deterministic-sh0-directional-mean-v3` identity and all 1,843,200 target bytes. The prepared field and camera arrays are authenticated against the stage. CPU validation rejected an attempt to resume the older corrected source checkpoint under the new identity.

[Prepared fixture readback](phase369_directional_fixture_readback.json) · [Directional backend acceptance](PHASE369_EXPERIMENTAL_CONDITIONED_BACKEND_GATES.md)

## Physical requirements

Use the pinned M4 supervisor with the shared 15% two-reading admission, original projection and population bounds and the frozen dependency inventory.

1. In one admitted diagnostic worker, use test-only observation of the normal directional training entry point for one update on the first camera. Observe the live mask and directional tile worklist. Require exactly row 713 and one nonempty selected interaction. Require its direct world-mean gradient bytes to appear in the actual training gradient, with a changed selected mean after the update. Compare the forward, loss, unselected mean gradients and all other parameter gradients to a separately instantiated fresh corrected-v3 session with identical inputs. Require exact bytes. Reopen the candidate step-1 checkpoint and verify its selected parameter and Adam first moment against the observation. Check that corrected v3 resume authentication rejects it. In the same diagnostic worker, compare fresh v3 and v4 steps on the second camera. Require native zero eligibility, zero directional worklist calls, and exact forward, loss and all gradient bytes.
2. Launch four fresh literal CLI subprocesses for 121 uninterrupted updates, a 119-update prefix, a two-update resume, and corrected preview. Require the exact alternating exposure in every segment. The step-120 population event must be nonempty. Match the event, sampler, lineage, RNG, next ID, optimizer state, all 19 tensors and complete checkpoint bytes between both step-121 endpoints. The public preview must report and authenticate the same v2 corrected descriptor, frame hash and decoded 640 × 480 RGB PNG.
3. Keep the diagnostic worker and the normal four-process evidence distinct. Preserve any failed gate and its outputs. The schedule and source tensors are fixed throughout this comparison.

This verifies the opt-in experimental path on one deliberately conditioned training fixture. Held-out reconstruction evaluation and performance selection have separate acceptance protocols.

## Reproduce

Use the pinned Phase 353 step-600 checkpoint, the Phase 345 corrected Kitchen descriptor, and the original Phase 341 store and Phase 331 training protocol.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
python "$d/prepare_phase369_directional_kitchen.py" stage \
  --stage-root "$NEW_PRIVATE_STAGE" --phase353-checkpoint "$P353_STEP600" \
  --kitchen-descriptor "$P345_KITCHEN_V3" --kitchen-storage "$P341_STORAGE" \
  --kitchen-protocol "$P331_KITCHEN_PROTOCOL"

python "$d/prepare_phase369_directional_kitchen.py" pack \
  --stage-root "$NEW_PRIVATE_STAGE" --stage-sha256 "$STAGE_SHA" \
  --phase353-checkpoint "$P353_STEP600" --packed "$NEW_PRIVATE_STAGE/packed" \
  --out "$NEW_CPU_READBACK"

export KITCHEN_PHASE369_PREPARED="$NEW_PRIVATE_STAGE"
python "$d/run_phase369_directional_restart.py" --attest-m4 --out "$NEW_PHYSICAL_REPORT"
```
