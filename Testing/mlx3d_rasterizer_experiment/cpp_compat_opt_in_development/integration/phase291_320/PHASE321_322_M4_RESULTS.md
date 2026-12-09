# Phase 321 and 322 M4 results

Both opt-in candidates passed their isolated physical contracts. The hypotheses and numerical gates were frozen before measurement. Each initial attempt stopped at its RGB comparison because the harness passed the singleton list returned by MLX VJP as an image. The corrected harnesses unpack that list. The two original workers, logs and source hashes remain recorded in the initial-attempt evidence.

## Phase 321 deterministic backward

The four fresh workers completed under the serial supervisor. On all five synthetic fixtures, all five parameter-gradient fields passed independent signed RGB VJP thresholds, four repeated dispatches returned bitwise-equal gradients, and candidate forward RGB matched the frozen renderer. The synthetic fixtures cover overlap, camera rotation, early termination, no visible points and empty population.

| Original checkpoint fixture | Frozen restore pairs passing | Candidate restore pairs passing | Candidate / frozen median first-step time |
|---|---:|---:|---:|
| Phase 287 failing quaternion at step 601 | 1/4 | 4/4 | 0.951 |
| Phase 296 failing scale at step 601 | 1/4 | 4/4 | 0.979 |
| Phase 318 seed 20404 at steps 601–605 | 1/4 | 4/4 | 1.002 |

Every candidate paired state and gradient comparison had a maximum absolute difference of zero. A separate live/restore pair reloaded the candidate at step 601 and had exact RGB, state and gradient equality through step 605. Initial candidate RGB matched frozen RGB on every measured camera. The first-step time ratio uses the final three paired trials per arm, so it is a performance screen. Across the workers, the peak admitted utilization was 30% and minimum sampled free memory was 63%. Peak observed allocator live-plus-cache was 89,518,351 bytes, across both trainer arms. The fixture matrix does not cross the next population edit.

[Verified Phase 321 receipt summary](phase321_physical_readback.json)

## Phase 322 tile-depth packing

The single fresh worker independently matched the expected tile IDs and offsets, RGB and signed projected VJP fields for all four synthetic fixtures. The three affected cases had maximum RGB differences of 0.1580694, 0.0885949 and 0.3859386 after correction. The ordinary partial-edge case remained bitwise identical. The no-visible plan passed and the planner rejected the 2,002,944-interaction case. The two authenticated original Phase 297 checkpoints retained exact tile lists and their captured RGB. They had 81,391 and 118,947 interactions and zero saturated keys. Peak admitted utilization was 25% and minimum sampled free memory was 63%.

The tile-key defect is separate from the earlier recovery mismatches. These results qualify the planner diagnostic, including projected VJPs for the tested lists. Qualification of real-scene training with changed membership and integration with the deterministic candidate require separate evidence.

[Verified Phase 322 receipt summary](phase322_physical_readback.json)

## Readback

Use the pinned interpreter from the active checkout. The summaries can be regenerated without GPU or image access after the original worker reports and artifact directories are present. Each script source, worker report, worker log, checkpoint marker, isolated runtime inventory and numerical gate is checked before emitting public evidence.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
r=results/phase291-320
python "$d/phase291_320/audit_phase321_322_physical.py" "$r/phase321-20261209-104609.json"
python "$d/phase291_320/audit_phase321_322_physical.py" "$r/phase322-tile-probe-20261209-104609.json"
```
