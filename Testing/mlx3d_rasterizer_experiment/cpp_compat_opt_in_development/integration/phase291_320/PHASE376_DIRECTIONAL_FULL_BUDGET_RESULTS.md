# Phase 376 directional trainer recovery across the full 600-step budget

The experimental version-4 trainer completed the entire 255-view, 640 × 480 Kitchen stream twice on the guarded M4. The instrumented 600-update reference and the five-process literal training chain produced byte-identical checkpoints, including all 19 tensors, optimizer and RNG state, and lineage. Their complete camera exposure matched across both sampler wraps at steps 256 and 511.

| Scheduled step | Cloned | Split | Pruned | Population |
| --- | ---: | ---: | ---: | ---: |
| 120 | 53 | 75 | 128 | 4,096 |
| 240 | 53 | 75 | 128 | 4,096 |
| 360 | 45 | 83 | 128 | 4,096 |
| 480 | 53 | 75 | 128 | 4,096 |
| 600 | 50 | 78 | 128 | 4,096 |

The reference observed **19 directional updates** across 18 distinct camera slots, starting at step 4 and ending at step 597. The other 581 updates produced no directional worklist. Maximum observed work per update was 2 selected rows, 2 row-tile interactions and 864 tile visits. The observer counted the worklist already produced on the host. The literal chain independently established exact endpoint parity.

A seventh admitted process rendered the corrected public preview from the restored checkpoint. Its authenticated PNG and decoded 640 × 480 RGB were reopened, and its float32 frame digest matched the internal preview evidence. The real step-600 checkpoint refused an additional step with exit code 1 and created no output. All 14 admission readings were 0% under the 15% ceiling.

The reference process took 54.121 s end to end. The five literal training children totaled 51.882 s, with maximum observed RSS across all children of 225,181,696 B. These times include different process and instrumentation boundaries. They are resource observations, separate from the paired timing campaign. This is recovery and observed activation evidence for the frozen seed and training stream.

The runner used [GitHub source `d141fce2`](https://github.com/KingdomDesignsConsulting/splat-apple/commit/d141fce2190820f714d71f1f198d7df89cf81c34). The independent readback reopened all 52 source blobs, checkpoint state, preview files and lease records. The terminal report SHA-256 is `858d79e95b138e3b96ef21884778495b6b916237b635fbe41dbc0ed1baefc6cf` and the exact final checkpoint SHA-256 is `c284a8bbb199f4f0ed5a91d4baaf660fa39edf9855b4c45cac586b9733947299`.

[Full-budget contract](PHASE376_DIRECTIONAL_FULL_BUDGET_CONTRACT.md) · [Independent readback](phase376_directional_full_budget_readback.json)
