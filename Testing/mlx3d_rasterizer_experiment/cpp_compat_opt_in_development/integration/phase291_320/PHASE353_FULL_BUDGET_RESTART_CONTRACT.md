# Phase 353 full-budget corrected SH0 recovery

Use the same authenticated 640 × 480 Kitchen training store and version-three descriptor as Phase 345. Keep seed 20402, 255 train-only views, the original sampler and population policy, and the 4,096-row start. The segmented branch starts from the independently reopened Phase 345 resumed step-121 checkpoint. The model, preview descriptor and training receipt of that handoff are byte-pinned. The authenticated 0 → 119 receipt and the resumed 119 → 121 receipt supply the first 121 actual view records. Input authentication adds no development or final images.

| Physical CLI | Steps |
| --- | --- |
| Fresh uninterrupted reference | 0 → 600 |
| First resumed segment | 121 → 239 |
| Across edit 240 and the first sampler wrap | 239 → 255 |
| Across the next two edits and through the second complete sampler traversal | 255 → 510 |
| Across the second sampler wrap and final edit | 510 → 600 |
| Corrected preview of the resumed endpoint | 600 |

The admitted workers run serially using the inherited lease and 15% admission ceiling. All existing free-memory, cache, live-plus-cache, thermal and tile interaction limits apply. A child has a fixed 240-second deadline. The comparison performs 1,079 new updates with no repeated timing chase.

Read each completed checkpoint, preview descriptor and receipt; authenticate each segment's predecessor before resume. Require exact global modulo-255 scheduled view indices, a nonempty population edit at each scheduled attempt (120, 240, 360, 480 and 600), and exact concatenated event records using the authenticated Phase 345 step-120 event and each resumed receipt. The policy attempts an edit every 120 steps and can produce a no-op. An observed no-op misses this workload’s predeclared nonempty-edit gate and retains its failed campaign evidence. Compare the entire endpoint checkpoint bytes, all 19 tensors, optimizer and RNG state, lineage, loss and internal preview descriptor/frame hashes. The one standalone preview must match the resumed runtime frame and authenticate its PNG. Compare the diagnostic losses at updates 255 and 510 on the same target input without requiring monotonic convergence.

After the preview, submit one additional step through the public CLI using the authenticated real step-600 checkpoint. It must exit with its exact step-limit diagnostic and create no output. The CPU preflight checks this same refusal with a clearly labeled surrogate step-600 header over the Phase 345 arrays, plus public validation of all 255 targets and the actual retained step-121 checkpoint. The real training result is established only by the guarded campaign.

From the active checkout with the pinned interpreter and retained private paths:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export PHASE345_FIXTURES="$p/phase345-prepared-streams/fixtures"
export KITCHEN_PHASE341_PREPARED="$p/phase341-streamed-kitchen-20261209-163521"
export PHASE353_ORIGIN="$p/phase345-corrected-streams-20261209-165311_artifacts/real_kitchen_4096x640x480_2_resumed.private"
python "$d/run_phase353_full_budget_restart.py" --cpu-preflight --out "$p/phase353-preflight-new.json"
python "$d/run_phase353_full_budget_restart.py" --attest-m4 --out "$p/phase353-full-budget-new.json"
```

[CPU preflight](phase353_cpu_preflight.json)
