# Phases 420–422 · Two-bank subtotal experiment

Proceed only on reviewed Phase 419 Kitchen routing to backward tile partials for both states, with the Phase 401 attribution margins. Require the measured leader to exceed the next backward substage by at least 1 ms, reach 10% of the complete step, and pass the Phase 419 ranking and stability checks. Room is conditional confirmation after Kitchen passes.

## Dependency argument

Phase 401 tile source fa1b608ae8f8564058569035fc9491190f05e0f970165f0f4ffa7eace20991ca is the control. Phase 420 source 0d22a0d58efc7b8277408e7b6fb30e4ccfb33f02ef08db6ee3b8dc18e0cbc3fe selects the bank by slot parity. Every lane takes every iteration of the uniform reverse loop. Each SIMD group's lane zero writes all 17 values, including explicit zeros on the dead path. One unconditional threadgroup barrier publishes these writes. Lanes 0 through 16 read each group subtotal in the original order and each writes its unique output. No other lane reads that output. The next iteration writes the other bank. All readers must arrive at the next iteration's unconditional barrier before any writer can reuse the first bank. The last iteration has no subsequent reuse. Empty lists perform no scratch accesses. Each threadgroup owns 1,088 scratch bytes. All original alpha decisions, clamp logic, replay, factors, packed row order and serial reduction remain unchanged.

Phase 420 checks an exact reversible source edit, uniformity, epoch ownership and rejection of the one-bank variant. Under lease it then compares Phase 401 and Phase 420 full native partial bytes. Reuse the mixed-group, signed, cutoff, early termination and ordered cancellation witness. Add a 33 × 33 ragged grid with empty, 1–4, 256–257 and 512–513 slot lists, four rotations of the live, dead, localized and clamped rows and signed cotangents. Require nonzero live and clamped contributions, zero dead and clamped shape entries, finite arrays and byte equality across all 17 fields. Retain the arrays privately. No scene inputs are consumed for the synthetic calculations.

## Training cost

Phase 421 Kitchen and Phase 422 Room use fresh independent workers, Phase 401 control tiles and the Phase 409 fixed filter in both arms. Reuse the exact Phase 401 engine and the original authenticated Phase 383 states. Validate actual dispatch order and counts, input signatures, packed plans and stable permutation, all partial bytes, loss, RGB, five gradients, 19 checkpoint tensors and whole checkpoint bytes. Keep the 20% dead-group floor in both states. If exactness or opportunity fails, defer timing. Record two warm and 12 measured alternating synchronized full-step pairs per state, always restarting from the same frozen state. Save every duration and memory reading. Require exactness throughout and paired median candidate/control at most 0.98 independently on both states. Preserve every failure and withhold expansion after a failed gate.

Use the Phase 412 admission scope, shared serial lease, two GPU readings at most 15% separated by at least two seconds, thermal and legacy checks, 20% free memory, 6 GiB cache and 13 GiB observed active plus cache. Probe between measured blocks outside clocks. Preserve the two-million interaction and replay limits, four-second settling and inherited worker timeout. Treat busy admission as incomplete. Keep training fixtures, raw arrays, plans and receipts private. No held-out, dev or source image access. No changes to qualified routes or release status.

## Reproduction

Use the Phase 417 pinned interpreter, four exported variables, integration directory d and private results directory p. For each reviewed predecessor freeze its stage, private report basename and SHA-256 in the new phase's phase291_320/phaseNNN_two_bank_control.json before preflight. Each stage includes only its own and earlier pins, so adding another receipt does not change historical sources. Run CPU preflight first and obtain independent review and queue clearance before each native launch.

```sh
umask 077
phase=420
run_id="$(date -u +%Y%m%d-%H%M%S)"
python -B "$d/run_phase420_two_bank.py" --phase "$phase" --cpu-preflight --out "$p/phase$phase-two-bank-cpu-$run_id.json"
python -B "$d/run_phase420_two_bank.py" --phase "$phase" --attest-m4 --out "$p/phase$phase-two-bank-$run_id.json"
```
