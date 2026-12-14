# Phases 441–445 · Rendering-only Room row expansion

This simulation tests physical renderer input size and tie handling. It reuses the five SH0 parameter arrays of the authenticated 4,096-row Room endpoint at step 241. Concatenate whole arrays in copy-major order. The source index in copy k becomes its original row plus 4,096 × k. Preserve opacity, colors, positions, scales and rotations, so repeated mass changes the image. No training, optimizer state, checkpoint lineage, learned density, reconstruction quality or deployment claim follows. Leave the original checkpoints, package, planner, camera geometry, renderer and limits unchanged. No source images, packed targets, development or final roles.

## 441 · CPU plan

Authenticate the Phase 394 source and installed cases and Phase 400 retained controls using Phase 436. Verify Phase 390 wheel bytes, original endpoint hashes, Room checkpoint header, 19 fields and descriptor identities. Hash each expanded parameter field, project the physical copies independently with the Phase 394 CPU estimator and require the original nominal and two-pixel padded counts times multiplicity. Require padded counts strictly below 1.8 million and physical rows at most 100,000. Check the unchanged corrected planner accepts exactly two million and rejects one more and negative totals. Exercise the population and padded boundaries.

| Phase | Original Room case | Copies | Physical rows | Expected interactions | Two-pixel padded |
| --- | ---: | ---: | ---: | ---: | ---: |
| 443 | 0 | 4 | 16,384 | 590,392 | 592,520 |
| 443 | 1 | 4 | 16,384 | 1,252,776 | 1,261,528 |
| 443 | 2 | 4 | 16,384 | 490,624 | 495,288 |
| 443 | 3 | 4 | 16,384 | 872,316 | 880,720 |
| 444 | 0 | 12 | 49,152 | 1,771,176 | 1,777,560 |
| 444 | 2 | 12 | 49,152 | 1,471,872 | 1,485,864 |
| 445 | 2 | 14 | 57,344 | 1,717,184 | 1,733,508 |

## 442 · Independent tiny raster oracle

Use a 17 × 17 raster with four tiles, including ragged edges. Place 19 visible projected rows at (8, 8), radius 32, equal depth 1, diagonal conic 0.001 and repeating red, green, blue colors. Require all four lists in original ascending ID order. The first opacity 0.001 must be below cutoff everywhere. All remaining opacities are 0.75. Compute each pixel by an independent float64 loop in known order using alpha = 1 − exp(−opacity × exp(power)), skipping alpha below 1/255 and stopping before transmittance falls below 0.0001. Require one cutoff and one early stop per pixel and maximum absolute channel error at most 0.000005. Swapping rows 1 and 2 must change some reference channel by more than 0.1. Require exact source and installed native frame, decoded bytes and ID hashes. This oracle concerns compositing and stable order for prescribed projected data. It makes no claim of independent full-scene projection equivalence.

## 443–445 · Actual Room frame checks

Each phase requires the full prior reviewed chain. Use separate checkout and fresh external isolated installed consumers. Repeat the tiny oracle, then run the original control once and the expanded case three times for each listed camera. Require each unmodified control to match the historical float RGB, decoded RGB, PNG and interaction count. Require exact source and installed signatures, PNGs, actual tile plans and repeats for the expanded frames. No cost inference.

Retain the standard saturated-depth planner and its actual two-million check before list expansion. Observe its real arguments and outputs without changing them. Recompute clipped 16-pixel rectangles from the actual projected inputs. Require exact per-row counts, valid offsets, per-tile membership, nondecreasing quantized depths, strictly increasing row IDs within ties, identical depth bins per copy, and at least copies minus one tied pairs per original interaction in aggregate. Reuse the qualified depth quantizer for this check. Completeness follows from correct counts plus membership and uniqueness. Abort if native list length differs from the preregistered physical workload. Recheck the source model after both modes.

Use independent serial lease admissions and scoped Phase 412 checks. Require two GPU readings at most 15% separated by at least two seconds, 20% free memory, clean thermal and power status, no competing named GPU workers and four-second settling. Retain the Phase 415 isolated probe before and after the suite and at each camera and multiplicity boundary. Keep 240 seconds per child, 6 GiB cache, 13 GiB observed active-plus-cache, 1,024-pixel side cap, dependency pins and checkout exclusion for the installed consumer. Preserve failures. Do not widen bounds, change tie handling, reorder cases or resume incomplete evidence.

## Reproduction

Use the frozen M4 interpreter and Phase 436 environment from Phases/active. Use fresh private paths for every attempt. Require review and queue clearance before each launch.

~~~sh
umask 077
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
id="$(date -u +%Y%m%d-%H%M%S)"
python -B "$d/phase441_population_plan.py" --out "$p/phase441-population-$id.json"
set -- --control "$sha441" "$report441"
phase=442
python -B "$d/run_phase442_population.py" --phase "$phase" "$@" --cpu-preflight --out "$p/phase$phase-population-cpu-$id.json"
python -B "$d/run_phase442_population.py" --phase "$phase" "$@" --attest-m4 --out "$p/phase$phase-population-$id.json"
~~~

Append every reviewed predecessor using `set -- "$@" --control "$sha" "$report"` and repeat both runner commands with fresh IDs for 443, 444 and 445 in order.
