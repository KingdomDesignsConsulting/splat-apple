# Splat-Apple Phases 261–290 adaptive training engineering report

The campaign expanded recoverable SH0 training to 50,000 Gaussians for 160 steps at 512×512, and sustained two 840-step runs at 25,000 Gaussians for 256×256. It confirmed the separate SH1 numerical contract and rejected two practical changes for integration. Cached targeting accelerated dynamic training but degraded Bonsai development scores. SH1 reached an intermediate Bonsai PSNR threshold earlier but degraded final PSNR and SSIM in every matched 600-step comparison. Use the original SH0 practical runtime and population policy for opt-in M4 research.

## Identities and methods

The clean starting tree was `a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11`. The selected runtime remains `4012b42e9bd541912d6ee9121d61cfae355e563e`, with the frozen Phase 230 objective at `2aed0f9d5977ec06f3000fa606b9ffd6970b0906`. Source digests, fixture identity, seed, artifact checksums, admission timestamps and exact worker parameters are in the public audits. Pinned runtime on the Apple M4 used Python 3.13.15, MLX and MLX-Metal 0.32.4, MLX3D 0.3.0, NumPy 2.4.2, Pillow 13.0.0 and tqdm 4.70.1.

The completed audits contain 47 fresh verified slots and six reused receipts from the initial Phase 287 attempt. These represent 53 distinct successful workers executed during the campaign. Two additional GPU attempts failed, one from a harness unpacking error and one from a quaternion continuation tolerance violation. Both original failures were retained. No prior-campaign workers were counted. Maximum admitted GPU was 26% and minimum admitted free system memory was 67%. Every worker used the existing two-sample 35% gate, 20% minimum free memory and machine-wide lease. Scale used the bounded two-million interaction planner. Complete warm steps, isolated diagnostics and wall-clock quality thresholds are reported separately.

## Actual phase sequence

| Phases | Result |
| --- | --- |
| 261–265 | [Four-cell harness](PHASE261_INTEGRATED_TRAINING_FOUNDATION.md), [combined cache comparison](PHASE262_DYNAMIC_TARGET_CACHE_INTEGRATION.md), [independent cache and recovery contract](PHASE263_INTEGRATED_DYNAMIC_CACHE_QUALIFICATION.md), [stage profile](PHASE264_DYNAMIC_TRAINING_PROFILE_AND_BASELINE.md), [first decision](PHASE265_ADAPTIVE_ARCHITECTURE_DECISION.md). |
| 266–270 | [Bonsai edit cadence](PHASE266_BONSAI_EDIT_CADENCE.md), [cache/population edit attribution](PHASE267_CACHE_POPULATION_ATTRIBUTION.md), [independent SH1 gradients](PHASE268_SH1_APPEARANCE_CONTRACT.md), [25k recovery](PHASE269_RECOVERABLE_SCALE.md), [second architecture review](PHASE270_ADAPTIVE_ARCHITECTURE_REVIEW.md). |
| 271 and 275 | [SH1 checkpoint and development pilot](PHASE271_SH1_RECONSTRUCTION_PILOT.md). Continued to the longer matched quality comparison. |
| 276 and 280 | [50k short recoverable scale and review](PHASE276_50000_GAUSSIAN_RECOVERY.md). Selected 25k for the duration qualification. |
| 285–286 | [Architecture review and integrated candidate](PHASE286_FINAL_INTEGRATED_TRAINING_CANDIDATE.md). Kept the frozen runtime pending the final matched trial. |
| 287–290 | [Real-scene quality](PHASE287_REAL_SCENE_RECONSTRUCTION_AND_TIME_TO_QUALITY.md), [extended stability](PHASE288_EXTENDED_DYNAMIC_TRAINING_AND_RECOVERY.md), [installed private package](PHASE289_TRAINING_PACKAGE_AND_APPLICATION_QUALIFICATION.md), [final engineering disposition](PHASE290_FINAL_ADAPTIVE_TRAINING_QUALIFICATION.md). |

Slots 272–274, 277–279 and 281–284 were left unused. At the first review, real-scene quality and diverging edits took priority over native tile changes. At the second, the SH1 and scale prerequisites justified separate prototypes. At the third, early SH1 gains only justified a longer trial and the scale work remained SH0. At the fourth, recovery evidence favored longer duration before raising the resource envelope. At the final review, the prior runtime remained the strongest supported choice. The 600-step comparisons subsequently reinforced that decision.

## Evidence and operation records

The [experiment ledger](EXPERIMENT_LEDGER.md) records the decisions, and the [decision ledger](ADAPTIVE_TRAINING_DECISION_LEDGER.json) records the scope and deferred work. [Published audit integrity](qualification_evidence/phase261_290/SHA256SUMS) covers the public JSON records. The [reproduction guide](PHASE261_290_TRAINING_QUALIFICATION_GUIDE.md) describes guarded Mac commands, resume behavior, the training API and both codecs. Original per-worker command lines, results, admissions and logs remain in the run-specific directories beneath the checkout's ignored `results/phase261-290`. The log and report checksums are published with their corresponding audits. Private checkpoint bytes, datasets and package binaries stay local.

## Ranked future investigations

1. Build a training-only Gaussian sparse-map and independent evaluation protocol for Bonsai. Compare camera conventions and initialization under matched development tuning before adding model complexity.
2. Improve Bonsai time to quality with attribution-guided population edits. Test scale and opacity sensitivity and predeclare a separate evaluation split.
3. Test longer 50,000-point real-scene recovery. Expand resolution or overlap one dimension at a time within the existing limits.
4. Reduce loss/projection cost while retaining population-selection semantics. Profile native backward at denser overlap if it dominates complete training.
5. Revisit SH1 regularization or activation after the evaluation and initialization work. Higher SH, graph compilation, mixed precision, a fully native rewrite, mobile and application deployment are lower-priority until there is evidence of practical benefit.
