# Phase 332 Kitchen archive replay

All six workers completed 600 steps and passed same-run checkpoint continuation. The three deterministic shuffle runs reproduced the Phase 331 endpoint state byte for byte and had zero recorded continuation differences. The median development gain at the predeclared per-seed time limits was **+4.0921 dB**. Full elapsed time rose **8.21%** at the median, exceeding the 5% qualification limit. [Preregistered contract](PHASE332_KITCHEN_ARCHIVE_REPLAY_CONTRACT.md) · [Independent readback](phase332_kitchen_archive_replay_readback.json)

| Seed | Fixed budget | Control step and time | Candidate step and time | Matched development ΔPSNR | Full elapsed ratio |
|---:|---:|---:|---:|---:|---:|
| 20402 | 11.6651 s | 600 at 10.8711 s | 540 at 10.5967 s | +4.0921 dB | 1.08215 |
| 20403 | 12.1310 s | 600 at 10.6941 s | 600 at 11.8258 s | +3.8474 dB | 1.10580 |
| 20404 | 12.1077 s | 600 at 10.9220 s | 600 at 11.7387 s | +4.1882 dB | 1.07477 |

The CPU readback validated 54 source hashes and all 60 archived checkpoints, covering 1,140 tensors. At their fresh step-600 endpoints, the original atomic controls differed from Phase 331 by +0.4200, +0.3227 and +0.2409 dB. Each worker excluded 0.047–0.055 s of synchronous archive work from the training clock. Peak admitted GPU utilization was 9% and the minimum sampled free memory was 51%. The replay used only the training and development cohorts. [Phase 331 results](PHASE331_M4_RESULTS.md) · [Independent readback](phase332_kitchen_archive_replay_readback.json)

Supervisor receipt SHA-256 `edaa0bd53648f80e926c8892b49789e3c471d89b3bbdde69acd1b9a0d5aa894d`.

Recompute the readback from the active checkout and the retained private inputs:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
r=results/phase291-320
PYTHONPATH=. python "$d/phase291_320/audit_phase332_kitchen_archive_replay.py" \
  "$r/phase332-kitchen-archive-20261209-143251.json" \
  --phase331-report "$r/phase331-kitchen-three-arm-20261209-131249.json" \
  --inputs "$r/phase331-kitchen-inputs-20261209-131213" \
  --out /tmp/phase332-kitchen-archive-replay-readback.json
```
