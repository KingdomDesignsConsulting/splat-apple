# Isolated world-gradient fork and projection reuse

Phase 377 identified the existing v4 backward's repeated world projection VJP as its largest isolated cost. The Phase 381 candidate keeps one original differentiable projection. A custom two-output position fork supplies its ordinary world position to projection and a byte-preserving direct view to the directional raster as a separate primal. The directional raster returns the same original center and conic cotangents, alongside the selected direct world gradient. The fork receives the complete accumulated ordinary gradient and direct cotangent, then picks between them with `mx.where` using the detached geometry selection mask. The no-selection control passes the ordinary gradient through the fork with no arithmetic on it. No extra gradient term is added into an unselected row.

This is an isolated integration module. It changes no trainer, renderer, checkpoint, descriptor, default, package or population policy. Both renderers receive the same authenticated endpoint parameter arrays and identical retained Phase 368 cotangents. Use Kitchen and Room for native loss and signed cotangents, plus a forced-empty signed control on each scene. The active expected masks contain Kitchen row 713 and Room rows 298 and 2209. Each active path must call the real directional pullback once with its exact mask. A forced-empty control must call it zero times. Do not replace a failing row or reference.

Before any timing, require exact forward RGB and all five world-gradient tensor bytes, including shape, dtype and signed zeros, throughout all six cases. Require every result finite. Reopen native arrays from the single retained NPZ. The diagnostic skips timing when any case fails its exact check and retains that failure. A supervisor PASS then means the experiment and receipt completed, while the numerical verdict remains failed.

With all six cases exact, measure only the four active cases. Run one untimed pair and five synchronized measured pairs per case, alternating order between current v4 and the fork. Use the same fixed inputs and cotangents and compare timed outputs for exact bytes outside the stopwatch. The measured interval includes VJP construction and device evaluation and excludes archived host-side comparison and file writes. Report per-case medians as diagnostic measurements. No training throughput or default promotion claim follows.

One M4 worker only, with the original two-sample 15% shared GPU admission, 20% free-memory floor, 6 GiB cache, 13 GiB live-plus-cache and 2,000,000 base/replay interaction limits. The experiment reads zero source, target, development or final image pixels and performs no update or checkpoint write.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export PHASE368_INPUT_ROOT="$p"
export PHASE375_CAPTURE_ROOT="$p/phase368-real-scene-mean-vjp-20261209-173152_artifacts"
python "$d/run_phase381_projection_fork.py" --cpu-preflight --out "$p/phase381-cpu-new.json"
python "$d/run_phase381_projection_fork.py" --attest-m4 --out "$p/phase381-native-new.json"
```

[CPU preflight](phase381_cpu_preflight.json)
