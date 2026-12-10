# Contending corrected training publishers preserve one completed result

Two separate processes reached the real corrected streamed trainer's publication path for the same new output directory. Each authenticated the same Phase 345 synthetic training bundle. Each then serialized a different qualified checkpoint with the original serializer and staged its own preview descriptor and receipt. The harness substituted archived numerical training results and a deterministic synthetic preview frame for each process. All output I/O used the original publisher.

A gate held both processes immediately before exclusive directory creation. The controller then allowed the first process to reserve the directory and paused it before linking any files. The second process failed its own creation attempt with `EEXIST`, leaving the reserved directory empty. The first process completed all three links. Its checkpoint, preview descriptor and receipt matched every byte of its uncontested control, and the receipt authenticated the checkpoint and preview descriptor.

A new process invoked after completion refused the same path and preserved all winner files. The second producer completed successfully on a fresh path and produced its distinct checkpoint and correctly bound marker. This covers competing processes on one local filesystem and a deliberate publication order. The harness blocked MLX imports. The experiment involved no GPU commands or Flash-iOS activity.

[CPU contention receipt](phase361_cpu_publication_contention_readback.json) · [Process-death recovery](PHASE348_PUBLICATION_FAULT_RESULTS.md) · [Operator recovery](PHASE360_CORRECTED_RUN_RECOVERY.md)

To reproduce with the exact selected production source and Phase 345 private artifacts, use the pinned interpreter.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
python "$d/phase291_320/phase361_training_publication_contention.py" \
  --phase345-report "$p/phase345-corrected-streams-20261209-165311.json" \
  --fixtures "$p/phase345-prepared-streams/fixtures" \
  --out "$p/phase361-publication-contention-$(date +%Y%m%d-%H%M%S).json"
```
