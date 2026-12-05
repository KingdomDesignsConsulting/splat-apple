# Phases 207 and 221 bounded tile expansion and memory

Prefix sums assign disjoint output spans to Gaussians. Each Metal thread emits the same row-major tile IDs in its span as the frozen planner. Quantization, key order, tile offsets and the projected compositor remain shared. The planner takes one host sizing read and caps actual interactions at 2,000,000 before expansion. In an adversarial 16,777,216-interaction case it rejected before allocating the tile list.

Six exact-contract cases included ties, visible dense and sparse input, a single point, invisible input and an empty scene. Sorted IDs, offsets and RGB were exact. Absolute gradient deltas were at most 5.07e−7 in means, 1.05e−7 in scales, 4.48e−8 in quaternions, 3.36e−8 in opacity and 8.57e−8 in SH0.

| Workload | Footprint | Backend | Interactions | Warm ms | Peak MiB |
|---|---|---|---:|---:|---:|
| 4096x128x128 | s0.025 | native | 8,903 | 37.51 | 14.64 |
| 4096x128x128 | s0.025 | bounded | 8,903 | 36.92 | 14.66 |
| 4096x128x128 | s0.14 | bounded | 40,041 | 37.91 | 14.96 |
| 4096x128x128 | s0.14 | native | 40,041 | 44.93 | 17.66 |
| 4096x256x256 | s0.035 | native | 17,751 | 70.56 | 35.51 |
| 4096x256x256 | s0.035 | bounded | 17,751 | 67.13 | 35.20 |
| 10000x256x256 | s0.035 | bounded | 45,719 | 82.71 | 48.32 |
| 25000x256x256 | s0.025 | bounded | 85,340 | 122.62 | 76.89 |
| 50000x512x512 | s0.018 | bounded | 238,282 | 346.49 | 212.57 |

The raw parent failed aggregation after all ten workers completed because the budget-rejection record appeared in the frame-checksum map. The CPU audit reproduced the result after excluding that event from the checksum map. It verified every original checkpoint, worker report, gate, manifest and log. The source used in the original run is archived. Future runs use the corrected checksum map.

[Audited evidence](qualification_evidence/phase201_230/phase207_tiles_1_audited.json) · [Original parent](qualification_evidence/phase201_230/phase207_tiles_1.json)
