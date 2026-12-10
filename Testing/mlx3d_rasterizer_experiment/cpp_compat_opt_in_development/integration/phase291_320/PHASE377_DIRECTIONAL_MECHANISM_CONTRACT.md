# Phase 377 isolated directional mean mechanism

This diagnostic uses the authenticated Phase 368 arrays at the exact Kitchen and Room projections, interaction lists, and loss cotangents. It tests existing pullback pieces at those inputs. It does not open either original scene or any prepared target pixels, enter a trainer, publish a model, or replace shipped code.

The CPU preflight reconstructs each retained selected mask from the pinned projection and checks the complete production worklist against an independent integer enumeration. Expect row 713, one replay and 310 tile visits in Kitchen. Expect rows 298 and 2209, 32 replays and 37,032 tile visits in Room. The 2,000,000 existing visit and raw-interaction limits apply separately. The M4 worker first checks the actual device eligibility mask, the standalone projected-center/conic-to-ordinary-world VJP against the archived integrated-v3 position gradient, and the staged stable-factor/replay/reduction output against the current production directional pullback. All arrays involved must match exact bytes.

As a separate experiment, the candidate device plan forms eligible flags and their prefix, uses a sorted-offset upper-bound lookup to compact increasing interaction positions, and checks visits in uint64 before allowing a tile dispatch. Sorting unique row/compacted-position keys retains the selected row's original interaction order. The actual device work list, row permutation and row-offset prefix must match the independently authenticated CPU plan byte for byte in both scenes. Its replay must produce the same output as the actual current production pullback before any timing samples begin.

Two unmeasured warmups precede seven measurements per scene in one guarded worker after both scenes qualify. The device and production host-plan order alternates across measurements. Inputs are already bound and realized. The paired host stopwatch encloses NumPy exposure of mask and native IDs/offsets, unchanged CPU planning and realization as MLX operands. A separately repeated diagnostic times the three pieces individually. The device-plan stopwatch encloses both selected-count and visit-count fences and final plan realization. Include the actual native eligibility declaration and any-selected fence, the ordinary position VJP with explicit realization, factor launch and its existing finite-result fence, the tile replay with an added explicit completion fence, and the ordered reduction with both finite-result checks. Preserve all raw durations and each stage median. Do not fold separate component medians into a predicted update duration. Native stages materialize dependent arrays and can change scheduler overlap and cache behavior. Mask, ordering, and whole result equality are checked outside the stopwatch.

This is a two-capture mechanism comparison, including the experimental device plan's actual cost at these captured list sizes. It establishes neither general device-plan validity nor an end-to-end optimization. It does not change the earlier elapsed decisions. Retain failure without choosing a different camera or changing boundaries. Continue to use the shared 15% M4 admission limit, 20% free-memory floor, 6 GiB MLX cache and 13 GiB live/cache limit.

From the GitHub checkout with the exact published capture files and pinned interpreter:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
export PHASE368_INPUT_ROOT="$PWD/results/phase291-320"
export PHASE375_CAPTURE_ROOT="$PHASE368_INPUT_ROOT/phase368-real-scene-mean-vjp-20261209-173152_artifacts"
python "$d/run_phase377_directional_mechanism.py" --cpu-preflight --out "$CPU_PREFLIGHT"
python "$d/run_phase377_directional_mechanism.py" --attest-m4 --out "$RAW_REPORT"
```
