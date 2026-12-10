# Prepared workflow across separately admitted processes

Use the exact Phase 336 Kitchen training-only bundle and verified receipt for seed 20402. Reproduce the same 121 training exposures, the step-120 population edit, the step-119 intermediate checkpoint and the two-update resume. The Phase 336 independent readback fixes the expected checkpoint, edit and preview hashes. No dataset file needs to be opened because the prepared bundle contains only training targets.

Run four consecutive workers in one exclusive campaign. Each requires two GPU readings at or below 15%. Each worker launches exactly one fresh Python interpreter and waits for it before its verification and existing cooldown. The Python interpreter runs the public module command with the inherited lease descriptor. Its wrapper verifies that the admitting parent still holds the lease after the child exits.

1. Train uninterrupted to step 121 with the public prepared trainer.
2. Train from the same prepared initial state to step 119.
3. Authenticate the previous worker and checkpoint, then resume in a fresh CLI process for exactly two more updates.
4. Verify the two final checkpoints and prepared preview descriptors, then invoke the public viewer in another fresh process. Require exact raw float32 frame, decoded RGB and PNG hashes against Phase 336.

Record each subprocess wall time and its macOS maximum resident memory in bytes. These measurements include interpreter setup and public CLI input and output operations. The workflow requires the expected hashes and a complete serialized worker chain.

From the active checkout, keep the Phase 331 and Phase 336 input exports from the Phase 336 contract.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
python "$d/run_phase337_prepared_process_restart.py" --cpu-preflight \
  --out "results/phase291-320/phase337-preflight-$(date +%Y%m%d-%H%M%S).json"
python "$d/run_phase337_prepared_process_restart.py" --attest-m4 \
  --out "results/phase291-320/phase337-prepared-restart-$(date +%Y%m%d-%H%M%S).json"
```
