# Two-update optimizer equivalence of the isolated projection fork

Use the original Phase 369 two-view corrected Kitchen fixture and two fresh v4 sessions with the same prepared parameters, descriptor identity, optimizer policy and sampler. In one session only, a test subclass substitutes the Phase 381 fork for the v4 render callable. Both call the original session step, including its actual loss, value-and-gradient, Adam update and population bookkeeping. Train view 49 is first and must activate directional row 713 once in each session. Train view 0 is second and must use no directional pullback. No edit is scheduled during these two steps.

Require exact float32 loss, RGB and all five gradient tensors at each step, plus exact full v2 checkpoint bytes and all 19 decoded fields. Only two authenticated prepared RGB8 frames are read, once each; their normalized arrays are reused for both arms. Read no source, development or final pixels. Save private evidence for numerical disagreements. There are no timing measurements, native behavior changes or production edits.

One M4 worker runs under the shared 15% admission ceiling, 20% free-memory floor, 6 GiB cache, 13 GiB live-plus-cache, and existing interaction/replay bounds.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export KITCHEN_PHASE369_PREPARED="$p/phase369-fresh-directional-kitchen-20261209-173744"
python "$d/run_phase382_fork_optimizer.py" --cpu-preflight --out "$p/phase382-cpu-new.json"
python "$d/run_phase382_fork_optimizer.py" --attest-m4 --out "$p/phase382-native-new.json"
```

[CPU preflight](phase382_cpu_preflight.json)
