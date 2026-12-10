# Corrected renderer at the exact tile interaction ceiling

Two fresh M4 CLI processes passed the frozen boundary checks. The renderer accepted exactly 2,000,000 interactions at 352 × 240 with 6,061 synthetic Gaussians, and its float32 frame and PNG were authenticated by their receipt hashes. Every decoded RGB pixel matched the independent expectation (55, 127, 199).

The second fixture adds 20 interactions by moving one transparent Gaussian's projected footprint. Its CLI exited 1 with the exact interaction-budget diagnostic, empty stdout and no output directory. The archived planner performs this check before allocating the expanded tile list. Separate CPU geometry readback authenticated both checkpoints and reproduced 2,000,000 and 2,000,020 interactions, respectively.

| Fixture | Expected interactions | Result | CLI wall time (s) | Peak process RSS (bytes) |
| --- | ---: | --- | ---: | ---: |
| Exact cap | 2,000,000 | Preview written and authenticated | 0.886 | 65,961,984 |
| Above cap | 2,000,020 | Rejected without publication | 0.196 | 59,359,232 |

The four admission readings were 0% under the shared 15% ceiling. The accepted fixture uses broad high-opacity Gaussians to bound per-pixel traversal, so its wall time does not predict a general scene at the same interaction count. No datasets were opened.

The physical source tree was published at GitHub commit 7205cbffa66a871ed953fd2c71ed2dbab820f410. Readback resolves the archived tree and verifies each source blob after subsequent preview edits.

[Acceptance contract](PHASE351_PREVIEW_CAPACITY_BOUNDARY_CONTRACT.md) · [CPU fixture readback](phase351_preview_capacity_cpu_readback.json) · [Native artifact readback](phase351_preview_capacity_m4_readback.json)
