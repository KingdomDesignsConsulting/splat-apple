# Phase 159 memory efficiency

Measured four process-isolated matched blocks. Median post-transition Phase 155 minus release delta was -0.00 MiB peak and -55.24 MiB cache. The rank8 candidate versus Phase 155 changed median peak by +0.00 MiB and retained cache by +66.69 MiB. Live MLX, allocator cache, and RSS are separate process measurements.

| Lifecycle point | Mode | Active MiB | Peak MiB | Cache MiB | RSS high water MiB |
|---|---|---:|---:|---:|---:|
| constructed | release | 80.54 | 80.64 | 0.16 | 227.85 |
| constructed | integrated | 80.54 | 80.64 | 0.17 | 225.83 |
| constructed | rank8 | 80.54 | 80.64 | 0.17 | 227.81 |
| first_frame | release | 80.52 | 84.64 | 4.25 | 231.49 |
| first_frame | integrated | 80.52 | 84.64 | 4.24 | 229.43 |
| first_frame | rank8 | 80.52 | 84.64 | 4.25 | 231.35 |
| fullhd_moderate | release | 107.20 | 2271.53 | 4175.17 | 306.69 |
| fullhd_moderate | integrated | 107.20 | 2132.45 | 4036.09 | 316.69 |
| fullhd_moderate | rank8 | 107.20 | 2132.45 | 4036.10 | 317.30 |
| highres_dense | release | 107.20 | 4541.31 | 6319.49 | 311.59 |
| highres_dense | integrated | 107.20 | 4541.31 | 6238.42 | 316.82 |
| highres_dense | rank8 | 107.20 | 4541.31 | 6184.20 | 317.41 |
| after_transitions | release | 80.52 | 4541.31 | 6078.82 | 311.59 |
| after_transitions | integrated | 80.53 | 4541.31 | 6018.58 | 316.82 |
| after_transitions | rank8 | 80.53 | 4541.31 | 6085.28 | 317.41 |
| released | release | 37.41 | 4541.31 | 6106.21 | 311.59 |
| released | integrated | 37.41 | 4541.31 | 6061.70 | 316.82 |
| released | rank8 | 37.41 | 4541.31 | 6124.39 | 317.41 |
| collected | release | 37.41 | 4541.31 | 6106.21 | 311.59 |
| collected | integrated | 37.41 | 4541.31 | 6061.70 | 316.82 |
| collected | rank8 | 37.41 | 4541.31 | 6124.39 | 317.41 |

The 6 GiB cache limit and 13 GiB combined observational ceiling remained in place. Resource release and garbage collection were observed without clearing MLX cache. The harness retains its last density fixture at the release observation, so the endpoint includes live scene memory and is not an empty-process measurement. No budget change, global cache clearing, automatic active sizing, or scratch pooling was accepted. Phase 158 reports the separate rank-traffic experiment.

At the moderate high-resolution checkpoint, rank8 minus Phase 155 changed the paired median by active +0.00 MiB, peak -622.97 MiB, cache -12.37 MiB, rss +0.93 MiB. This is a process checkpoint, before the dense workload raises the high-water mark.
