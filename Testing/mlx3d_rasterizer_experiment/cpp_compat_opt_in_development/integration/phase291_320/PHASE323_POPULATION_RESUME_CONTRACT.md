# Phase 323 recovery across a scheduled population edit

Use the three original Phase 295 filename-order Bonsai checkpoints after step 600, with the original 256 × 192 training and development protocol. Keep the opaque input identity, initial tensor hash, sampler, objective, per-field Adam, point cap and 120-step policy. Compare the selected Phase 260 SH0 trainer with the Phase 321 full-population derivative. Each worker uses one seed and runs both arms serially. The order is candidate first on 20402 and 20404, and control first on 20403. These runs use the original tile planner. The only target images loaded are the 125 scheduled training views and the 15 original development views.

Train each arm from step 601 through step 719. Save that arm's own checkpoint and require an exact round trip before testing its uninterrupted live instance against the restored instance for steps 720–725. Require a nonempty scheduled edit at 720 on the existing policy. Require exact checkpoint state on load and exact first-step RGB between live and restored within each arm, plus exact ordered clone, split and prune stable IDs, child identities, parents, counters, policy, sampler, RNG and integer observation state. Check the edit independently against the prior IDs and parents. Verify exact survivor moments, zero child moments and reset scores and observations immediately after edit. All floating state uses the unchanged rtol 3e-4 and atol 8e-6 at every continuation step. Record later RGB exactness for diagnosis. Preserve both original controls and the four arm-local before/after files per seed.

Record synchronized full training step times and report median and P95 for steps 606–719. The first five steps are excluded as warm-up. Timings do not include target decoding, resource sampling, serialization, paired edit inspection or evaluation. Record allocator/cache high-water and RSS observations. The trace retains per-step population and all memory measurements. Use the existing supervisor's serial M4 lease and two utilization readings, 20% free memory floor, 6 GiB cache, 13 GiB active-plus-cache ceiling and 2 million tile interactions. Recheck thermal status and free memory before each arm, after every ten training steps, and during continuation.

Use the frozen forward renderer at the endpoint on all 15 development views for each live arm. The per-seed PSNR/SSIM differences are descriptive measurements of this short continuation and cannot determine a promotion. An independent reviewer must reconcile the per-step evidence, edit IDs, scope and guards before considering a longer recovery or matched quality qualification.

From the checkout, with `BONSAI_IMAGES_2` set to the authorized shared Bonsai `images_2` directory, run the pinned environment through the retained supervisor:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
stamp=$(date +%Y%m%d-%H%M%S)
conda run --no-capture-output -n splat_apple python "$d/run_phase323_population_resume.py" --attest-m4 --out "results/phase291-320/phase323-population-$stamp.json"
```
