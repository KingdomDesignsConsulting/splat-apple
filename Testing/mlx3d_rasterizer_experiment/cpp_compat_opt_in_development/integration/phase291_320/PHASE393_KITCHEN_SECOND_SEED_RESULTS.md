# Phase 393 Kitchen second-seed time-to-quality result

**Pass.** On Kitchen seed 20403, both routes met the frozen development threshold at observed step 240 in all three pairs. The median B/A crossing ratio was **0.932387**, a **6.76%** reduction in elapsed training time. Phase 392 measured 6.33% on seed 20402. These are two separately qualified seeded configurations on one scene and pinned M4 environment. The initializer, sampler order and seeded population RNG vary together across configurations. [Previous result](PHASE392_KITCHEN_TIME_TO_QUALITY_RESULTS.md)

| Pair | Order | v4 crossing | Compact-loss crossing | B/A |
| --- | --- | ---: | ---: | ---: |
| 1 | A/B | 23.243 s | 20.649 s | 0.888399 |
| 2 | B/A | 21.962 s | 20.477 s | 0.932387 |
| 3 | A/B | 21.993 s | 20.541 s | 0.933974 |

Initial means were 12.899696 dB PSNR and 0.313983 SSIM. At step 240 both routes scored 15.964548 dB and 0.346128, passing the 15.909996 dB target and the initial SSIM floor. Paired ratio spread was 1.051300. Per-arm crossing spreads were 1.058299 and 1.008370, and full-training spreads were 1.037047 and 1.006106. All passed.

The shorter observed endpoint times were 50.272, 49.967 and 50.099 seconds. Each selected v4 step 540 and compact step 600 on the same exact trajectory. Compact loss's selected state scored **0.194231 dB lower PSNR and 0.003855 lower SSIM** at all three common budgets. Preserve this later-snapshot caveat with the first-crossing result.

The fresh retry verified six workers, 3,600 updates, 60 exact checkpoints, 1,140 decoded tensor fields and 89 source identities. All workers shared the same camera exposures, five population edits, and 19 directional-active updates. The frozen fixture retained all 255 training views and 12 development cameras and targets. The first attempt's archive-reader failure was corrected and no workers were reused. [Failure and correction](PHASE393_KITCHEN_FIRST_ATTEMPT_READBACK.md)

Separate training and scoring workers had peak admissions of 11% and 14% under the 15% ceiling. Minimum sampled free memory was 42% and 47%, and maximum live plus cache was 6,451,963,065 and 4,591,447,994 bytes. Independent scoring readback verified all 132 rows, 12 development target reads and zero training or final image reads. All final views stayed sealed.

| Private evidence | SHA-256 |
| --- | --- |
| Fixture receipt | `fe0d1ee0038510e89e8dc089d00b07d8ba5d4e0a640e1c23ba113620982de3ca` |
| Complete training supervisor | `e768794adbdc78ffe3e6248f674846abea94b60f91c074a2f5bdd16a825c5d37` |
| Training log | `df396a4332281636c9506cca068fede88c9802e0abde058f869c186aca776aa3` |
| Scorer CPU preflight | `e3168f8671e641b56585bb67e29c786a9e42cd6d6e571df3345b6b32caa6e036` |
| Native scorer supervisor | `031265497a5d353d1b681aa3e76be445774860324db6e21c8a5ad73ce62abaeb` |
| Score journal | `6fe2398e6d83c26c5699911b43d8f5a40270e2e3ffb84369db76a8c2403d2090` |

Keep compact loss opt-in. Broader scene, hardware and final-view quality require separately frozen tests.

## Reproduction

From `Phases/active`, using the pinned Splat-Apple CPython 3.13 environment:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
run_id="$(date -u +%Y%m%d-%H%M%S)"
umask 077
export PHASE393_KITCHEN_SEED="$p/phase393-kitchen-seed20403-20261211-222259"
export PHASE393_KITCHEN_SEED_SHA256=fe0d1ee0038510e89e8dc089d00b07d8ba5d4e0a640e1c23ba113620982de3ca
export PHASE393_P392_SCORE_REPORT="$p/phase392-kitchen-score-20261211-204440.json"
python -B "$d/run_phase393_kitchen_training.py" --cpu-preflight --out "$p/phase393-training-preflight-$run_id.json"
python -B "$d/run_phase393_kitchen_training.py" --attest-m4 --out "$p/phase393-training-$run_id.json"
```

The CPU fixture can be assembled from the authenticated archives with `python -B "$d/prepare_phase393_kitchen_seed.py" --out <fresh-directory>`. After independently verifying the exact six-worker training result, bind its report path and SHA-256 to `PHASE393_TRAIN_REPORT` and `PHASE393_TRAIN_REPORT_SHA256`. Also bind `PHASE392_KITCHEN_COMPANION` to the original private Phase 392 companion, `PHASE376_INPUT_ROOT` to `"$p"`, and `PHASE376_DESCRIPTOR` to `"$p/phase376-directional-full-budget-fixture-20261209-180126/descriptor.json"`. Then run `run_phase393_kitchen_dev_score.py --cpu-preflight --out <fresh-report>`, followed by the same command with `--attest-m4` and a separate fresh output for the leased scorer.

[Frozen Phase 393 contract](PHASE393_KITCHEN_SECOND_SEED_CONTRACT.md)
