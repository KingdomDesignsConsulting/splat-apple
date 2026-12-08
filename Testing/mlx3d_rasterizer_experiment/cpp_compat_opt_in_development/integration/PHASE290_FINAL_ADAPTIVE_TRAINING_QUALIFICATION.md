# Phase 290 — Final adaptive training qualification

Retain the opt-in SH0 practical trainer at `4012b42e9bd541912d6ee9121d61cfae355e563e` with the original population policy and frozen Phase 230 objective. This campaign provides fresh scale and installed-package evidence. Production training is unqualified.

## Mathematical contracts

| Area | Result and scope |
| --- | --- |
| Frozen 3D means, scales, quaternions, opacities and SH0 | Compared across matched frozen/cached training. Maximum absolute deltas were 5.59e-9, 2.04e-10, 2.68e-10, 1.17e-10 and 9.83e-11 respectively. |
| Projected means, covariance, color and background | Prior independent projected and 3D reference qualification applies to the unchanged paths. No new full sweep in this campaign. |
| Cached loss and upstream VJP | Six image shapes. Image VJP matched exactly. Transaction, eviction, cache reconstruction and next-step checks passed at the tested inputs. |
| SH1 color and view-direction gradients | Three orientations with 64 points each, independent float64 reference. Maximum absolute errors of 5.7e-8 for RGB, 3.15e-9 for view-dependent position gradients and 1.29e-8 for coefficient VJPs. Zero higher bands reproduced SH0 RGB bitwise. |
| Stable IDs, lineage, optimizer remapping and rollback | Existing SH0 checkpoint and edit contracts exercised in fresh source and installed trials. Experimental SH1 child coefficients and zero child moments passed. |
| Original forward rendering | Protected source identities verified. Existing bitwise forward qualification retained. |

[Cache contract](PHASE263_INTEGRATED_DYNAMIC_CACHE_QUALIFICATION.md) · [SH1 reference and VJPs](PHASE268_SH1_APPEARANCE_CONTRACT.md)

## Engineering dashboard

| Objective | Disposition |
| --- | --- |
| Fixed and dynamic SH0 | Retained as bounded opt-in M4 research. |
| Combined dynamic/cache | Rejected for selection. Dynamic elapsed improved 4.91–18.51% across four matched real-scene development blocks. Both Bonsai blocks lost PSNR and SSIM. |
| Adaptive densification | Partial. Measured two cadence alternatives with mixed time and quality. Retained original cadence. |
| Cloning, splitting, pruning | Original bounded operations retained. No independently beneficial new splitting or pruning threshold established. |
| Higher-order SH | SH1 mathematical and checkpoint prototype passed its scoped tests. All four 600-step batches lost final PSNR and SSIM compared with SH0. SH2, SH3 and degree scheduling deferred. |
| Reconstruction | Final SH0 Fern 23.193–23.497 dB and 0.79885–0.80223 SSIM. Bonsai 13.010–13.569 dB and 0.36595–0.36773. Development protocol and 256×192 images. |
| Time to quality | Bonsai SH1 first reached 12.938 dB at step 180 in both blocks. SH0 first reached it at step 300. Final and sampled equal-time quality favored SH0 in all blocks. Fern threshold latency was mixed. |
| Largest storage-only claim | 50,000 rows, retained Phase 258 storage-only result. |
| Largest short executable and recoverable claim | 50,000 to 50,122 Gaussians at 512×512, 160 synthetic steps per trial, ~191,000 sampled end-view interactions and ~318 MiB peak MLX. |
| Largest sustained claim | 25,000 to 25,658 Gaussians at 256×256 for 840 synthetic steps, 21 edits per trial, ~88,000 sampled end-view interactions and ~111 MiB peak MLX. |
| Largest real-scene trial in campaign | 4,096 initial Gaussians, up to 4,410 during SH1 comparison, 256×192, 15 train and five development views per scene, 600 steps. |
| Checkpoint recovery | Exact stored state and next RGB in the completed 50k and 25k trials. One real-scene SH0 attempt exceeded the quaternion continuation tolerance before a verified retry passed. Long-run equality remains unmeasured. |
| Native projection and backward | Profiled. At 25k, projection including VJP was 10.914 ms and compositor including VJP 4.297 ms, both separately synchronized diagnostic measurements. |
| Memory efficiency | Measured scale envelope. No new allocator, precision or intermediate-storage policy accepted. |
| GPU population, compiled Adam, mixed precision and multiview | Deferred. No new runtime acceptance claim. |
| Private package | Fresh isolated install and state transaction smoke passed for the retained SH0 trainer. |
| Application compatibility | Unqualified for imported trained models and deployment. |

[Scale recovery](PHASE276_50000_GAUSSIAN_RECOVERY.md) · [Sustained measurements](PHASE288_EXTENDED_DYNAMIC_TRAINING_AND_RECOVERY.md) · [Real-scene metrics and failure record](PHASE287_REAL_SCENE_RECONSTRUCTION_AND_TIME_TO_QUALITY.md)

## Release disposition

Keep the original forward renderer `0063302` and recommended experimental forward renderer `c9e7c1a` under their original qualification. Phase 200 `a1ad058` and Phase 230 `2aed0f9` retain their separately qualified training scope. Keep Phase 260 population training at `4012b42` as the recommended research trainer and `a287d22` as its complete source/evidence baseline. The experimental branch adds qualification and an optional SH1 path. Keep the original policy, the existing private wheel scope and the production defaults. Broader hardware, full-resolution reconstruction, portable application deployment and production training remain unqualified.
