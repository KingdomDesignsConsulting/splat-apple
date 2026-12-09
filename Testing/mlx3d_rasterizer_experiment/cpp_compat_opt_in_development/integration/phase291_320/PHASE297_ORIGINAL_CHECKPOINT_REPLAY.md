# Phase 297 original checkpoint replay

Both original checkpoint files reproduced a step-601 tolerance violation between freshly restored sessions. This isolates variability after deserialization. The original live training process and writing a fresh checkpoint were unnecessary to reproduce the failure. It does not identify the particular kernel or establish the cause of every historical failure.

The two leased M4 workers completed their diagnostic protocols. For each checkpoint, four pairs of fresh loads passed exact stored-state comparison, then executed the original next camera exactly once through the frozen trainer. Each comparison checked next RGB bitwise and floating state at the original absolute 8e-6 and relative 3e-4 tolerances. Both sessions produced identical RGB in all eight pairs. The gradients returned by the same training call that performed Adam varied. Integer state was checked exactly. Results refer to independently initialized pairs on this host and within each worker invocation.

| Original checkpoint | Continuation camera | Candidate child and field | Violating pairs | Largest paired parameter difference |
|---|---|---|---:|---:|
| Phase 296 shuffled Bonsai, seed 20404 | DSCF5668.JPG, index 90 | child 5088, parent 3793, row 4084, scales | 4/4 | 0.004796267 |
| Phase 287 original failed SH0, seed 20403 | DSCF5565.JPG, index 0 | child 5150, parent 974, row 4136, quaternions | 3/4 | 0.000024304 |

All observed state violations were in the fields above. The doubled restores exactly matched before step 601. The targeted children had zero first and second moments in the step-600 files, so their first post-edit update can be sensitive to a small gradient difference. The [public replay evidence](phase297_restore_replay.json) includes the pre-step and post-step monitored rows, actual gradients and moments, full-state hashes, admission samples, worker and original checkpoint identities. Raw per-tensor results and single-dispatch projected-reference captures remain in the private run directory. The reference dispatch occurred after all four pairs and did not influence their outcomes.

The sorted control remains selected. No performance or quality candidate qualified from this diagnostic. Preserve both failed checkpoints, their original logs and the earlier Phase 287 passing retry. Correctness attribution requires independent examination of the actual projected geometry and gradient accumulation at these rows.

## Reproduction

Run from the original project root containing the shared scenes and active checkout. The runner requires the preserved Phase 296 and Phase 287 original files in their recorded private locations, the prepared seed-20404 bundle and the original Phase 287 legacy image fixture. The operator set these environment variables and invoked the script with the splat_apple Python 3.13.15 interpreter. The path in the output records the actual run name. Use a fresh output name for a new run.

```zsh
export SPLAT_SCENE_ROOT="$PWD"
export BONSAI_IMAGES_2="$PWD/Scenes/360_v2/bonsai/images_2"
cd Phases/active
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
out="results/phase291-320/phase297-replay-$(date +%Y%m%d-%H%M%S).json"
conda run --no-capture-output -n splat_apple python "$d/run_phase297_replay.py" --attest-m4 --out "$out"
```

Original report name: `phase297-replay-20261209-001647.json`. The original two-source run used the existing supervisor, six pinned wheels and the unchanged runtime, resource and tile-list guards. No final cameras were used in either replay. The Phase 287 fixture checks the original image and map hashes, verifies its complete training identity and excludes overlap with the final camera list before loading images. The Phase 296 branch checks the camera bundle, receipt and selected image hashes.
