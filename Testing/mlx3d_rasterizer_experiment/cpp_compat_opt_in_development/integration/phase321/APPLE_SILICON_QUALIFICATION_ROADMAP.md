# Apple Silicon qualification roadmap

Status at Phase 392 · December 11, 2026

The verified baseline is the opt-in M4 workflow on macOS 26 arm64 and CPython 3.13. The private compact-loss CLI passed the installed Room restart, PLY export and corrected preview on the pinned fixture. Phase 392 established a 6.33% median time-to-quality improvement on one Kitchen initialization. Keep compact loss experimental while expanding the evidence. [Installed Room qualification](../phase291_320/PHASE390_INSTALLED_COMPACT_LOSS_RESULTS.md) · [Kitchen development result](../phase291_320/PHASE392_KITCHEN_TIME_TO_QUALITY_RESULTS.md)

| Track | Open blocker | Next qualification gate |
| --- | --- | --- |
| **Room development quality** | **Blocked at 14 of 15 accepted development poses** on the fixed 251-camera map. Phase 396 recovered rank 194. Rank 300 remains short on inlier count and spatial coverage. | Audit training-only multiview tracks for distributed support before qualifying any replacement map. Require all 15 poses, an authenticated companion and separately admitted scoring. [Phase 396](../phase291_320/PHASE396_ROOM_RANK194_TRAINING_POSE_POOL_RESULTS.md) |
| **Sustained renderer coverage** | The installed corrected preview reproduced float RGB and PNG on the pinned Room camera. This leaves multi-camera, multi-resolution and repeated rendering unqualified for the installed compact-loss workflow. Compaction failed its two-scene cost gate. Projection reuse passed exactness and cold recovery but missed the active Kitchen full-step cost threshold. | Exercise the existing corrected renderer from authenticated installed checkpoints across Kitchen and Room cameras, multiple resolutions and repeated frames. Freeze output comparison, elapsed time, live/cache memory and interaction limits before launching. Verify output parity and bounded behavior under sustained use. Require a fresh two-scene cost gate for any renderer optimization that advances. [Installed preview](../phase291_320/PHASE390_INSTALLED_COMPACT_LOSS_RESULTS.md) · [Compaction](../phase291_320/PHASE373_COMPACTION_COST_RESULTS.md) · [Projection reuse](../phase291_320/PHASE383_PROJECTION_QUALIFICATION_RESULTS.md) |
| **Broader Apple Silicon testing** | Native workflow evidence is scoped to the pinned M4 environment. Install, training, checkpoint recovery, export, preview and resource behavior are unqualified on other Apple Silicon configurations. | Freeze a support matrix, starting with one available non-M4 configuration. Record SoC, memory, macOS, Python and dependency versions. Run the same authenticated install, train, cold restart, export and corrected preview checks. Define per-device numerical and performance criteria before execution and publish supported configurations only after those checks pass. [Verified environment and workflow](APPLE_SILICON_WORKFLOW_HANDOFF.md) |

## Room recovery

Phase 396 recovered rank 194 with 51 of 186 inliers, 27.42% consensus, 3.6042 px p95 reprojection error and six occupied cells. The camera pool was chosen using a training-camera bracket and the original pose gates were preserved. Rank 300 remains the sole rejection. Its source support concentrates in one corner. Training-only verified pairs suggest a small multiview track audit on scratch data. [Phase 396 result](../phase291_320/PHASE396_ROOM_RANK194_TRAINING_POSE_POOL_RESULTS.md)

1. Form unique multiview candidate tracks from authenticated training-only observations and qualify their geometry on the unchanged calibration. Verify that candidate support extends across multiple proxy grid cells and retain the original map.
2. If the audit supports a separately qualified replacement map, revalidate all 15 development poses under the original numerical thresholds. The current 14 accepted poses remain valid for their original map identity.
3. Once all 15 are independently verified, bind the development companion and freeze the paired Room comparison under the shared GPU lease. Keep all 41 final views sealed. The original 255-registration gate remains incomplete. Renderer qualification can proceed on authenticated training cameras.

## Execution order

1. Run the already identified second Kitchen initialization gate for compact loss. Retain the common-time quality comparison, since the later compact-loss snapshot in Phase 392 scored lower than the earlier v4 snapshot on the same trajectory.
2. Prepare the Room recovery protocol and the sustained renderer fixtures on CPU while arranging access to a non-M4 test host. Renderer coverage can proceed on authenticated training cameras independently of the Room development-pose gate.
3. Qualify the sustained installed renderer and then reproduce the frozen workflow on the first non-M4 configuration. Publish source identities, acceptance outcomes and resource measurements on the experiment branch. Keep raw artifacts private and preserve the existing single-worker lease and 15% admission ceiling on the shared M4.
