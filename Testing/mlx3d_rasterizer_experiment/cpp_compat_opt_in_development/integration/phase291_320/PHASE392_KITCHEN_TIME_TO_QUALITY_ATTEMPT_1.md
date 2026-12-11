# Phase 392 Kitchen time-to-quality attempt 1

**Training admission incomplete.** The first native campaign completed three of six fresh workers. The fourth worker could not obtain two consecutive GPU readings at or below 15% in the existing 12-attempt window. The supervisor released the machine-wide lease. The development scorer did not run, and training used only the existing training fixture.

| Pair | Arm | Synchronized training clock | Verified result |
| --- | --- | ---: | --- |
| 1 | v4 | 57.371 s | Phase 376 endpoint exact |
| 1 | Compact loss | 54.816 s | Exact endpoint and all eleven observations against v4 |
| 2 | Compact loss | 54.971 s | Exact endpoint and all eleven observations against v4 |

The completed workers covered 1,800 updates and 30 positive-step checkpoints plus three identical initial states. An independent CPU audit verified 84 source files, all 30 archives and 570 tensor fields, retained endpoint identities, and the lease sequence through release. Peak admitted utilization was 11%, minimum sampled free memory was 45%, and peak observed live plus cache was 6,451,608,221 bytes. The fourth worker waited through samples of 19%, 27%, 28%, 25%, 18%, 10%, 24%, 22%, 11%, 25%, 10% and 23%. No quality scores were measured. Step-zero clocks differed sharply between the first worker and the next two, which limits interpretation of this partial timing set. Keep the artifacts private and rerun a fresh A/B, B/A, A/B sequence when the shared queue permits.

| Evidence | SHA-256 |
| --- | --- |
| Private training supervisor receipt | `cac5628cf6a53ebcc1ed391b66b213b3a2e0cb6af9ff9395c593086989f08d3e` |
| Private training supervisor log | `5d3597bfec2a4912eb85b3981ca75bdbcdba2fcf298fa8bd827cfc9b40d690d9` |

[Protocol](PHASE392_KITCHEN_TIME_TO_QUALITY_CONTRACT.md) · [Verified development companion](PHASE392_KITCHEN_DEV_COMPANION_RESULTS.md)

## Reproduction

From `Phases/active` with the pinned Splat-Apple Python 3.13 environment:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export PHASE376_INPUT_ROOT="$p"
export PHASE376_DESCRIPTOR="$p/phase376-directional-full-budget-fixture-20261209-180126/descriptor.json"
export PHASE389_P376_REPORT="$p/phase376-directional-full-budget-20261209-180332.json"
export PHASE392_P389_REPORT="$p/phase389-paired-loss-20261211-100352-retry.json"
run_id="$(date -u +%Y%m%d-%H%M%S)"
umask 077
python "$d/run_phase392_kitchen_training.py" --cpu-preflight --out "$p/phase392-kitchen-training-preflight-$run_id.json"
python "$d/run_phase392_kitchen_training.py" --attest-m4 --out "$p/phase392-kitchen-training-$run_id.json"
```

After independent validation of a complete exact six-worker report, set `PHASE392_TRAIN_REPORT` to that report and `PHASE392_TRAIN_REPORT_SHA256` to its verified digest. Set `PHASE392_KITCHEN_COMPANION` to the private companion directory and `PHASE392_KITCHEN_COMPANION_SHA256` to its verified receipt digest. Run `run_phase392_kitchen_dev_score.py --cpu-preflight --out <fresh-report>`, then the same script with `--attest-m4 --out <fresh-report>` for native scoring under the lease.
