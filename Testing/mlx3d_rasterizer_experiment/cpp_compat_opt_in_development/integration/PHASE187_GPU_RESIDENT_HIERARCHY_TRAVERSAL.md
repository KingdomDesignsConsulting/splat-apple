# Phase 187 GPU-resident hierarchy traversal

The prototype builds Morton-ordered clusters on the GPU and retains an inverse mapping to original Gaussian identities. It rejects a cluster only when a padded upper bound places all of its centers behind the native near plane. That native predicate is independent of covariance and support radius. Laterally offscreen geometry still flows through native visibility. Binary64 checks reject any false-negative result in these fixtures.

| Fixture | Points | Leaf size | Build ms median | Storage bytes | Nodes tested | Mean nodes rejected | Mean splats rejected | Median node-only ms | Median expanded ms | Median flat ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| behind | 500000 | 64 | 494.033 | 2187512 | 7813 | 5858.5 | 374944 | 0.914 | 0.954 | 1.026 |
| behind | 500000 | 256 | 9.247 | 2046896 | 1954 | 1463.3 | 374613 | 0.827 | 0.843 | 0.971 |
| behind | 500000 | 1024 | 10.640 | 2011736 | 489 | 365.3 | 374101 | 0.830 | 0.832 | 1.014 |
| lateral | 500000 | 64 | 24.807 | 2187512 | 7813 | 0.0 | 0 | 0.865 | 0.922 | 0.984 |
| lateral | 500000 | 256 | 8.522 | 2046896 | 1954 | 0.0 | 0 | 0.876 | 0.889 | 0.958 |
| lateral | 500000 | 1024 | 9.848 | 2011736 | 489 | 0.0 | 0 | 0.909 | 0.892 | 0.913 |
| visible | 500000 | 64 | 24.379 | 2187512 | 7813 | 0.0 | 0 | 0.933 | 1.001 | 1.039 |
| visible | 500000 | 256 | 10.181 | 2046896 | 1954 | 0.0 | 0 | 0.858 | 0.875 | 0.945 |
| visible | 500000 | 1024 | 8.468 | 2011736 | 489 | 0.0 | 0 | 0.841 | 0.822 | 1.005 |
| fern | 10091 | 64 | 96.823 | 44156 | 158 | 0.0 | 0 | 0.903 | 0.879 | 0.544 |
| fern | 10091 | 256 | 1.839 | 41324 | 40 | 0.0 | 0 | 0.962 | 0.932 | 0.590 |
| fern | 10091 | 1024 | 1.920 | 40604 | 10 | 0.0 | 0 | 0.953 | 0.923 | 0.598 |
| bonsai | 206613 | 64 | 11.981 | 903948 | 3229 | 51.5 | 3296 | 0.969 | 0.948 | 0.679 |
| bonsai | 206613 | 256 | 4.614 | 845844 | 808 | 8.3 | 2133 | 0.949 | 0.886 | 0.626 |
| bonsai | 206613 | 1024 | 4.696 | 831300 | 202 | 0.8 | 853 | 0.937 | 0.921 | 0.646 |

The node-only timing covers traversal of resident bounds. Expanded timing includes materializing the per-Gaussian visibility mask. Construction includes GPU sorting, grouping, bound reduction and evaluating the stored mapping. Node counts use the measured rejected populations and the known leaf occupancy. Inputs were already resident. The prototype does not upload a host-built hierarchy. Timings alone do not establish renderer speedup.

## Decision

Qualified GPU-resident prototype. At leaf size 256 the behind-camera fixture rejected roughly 375,000 of 500,000 splats per view. Bonsai reached 12,544 rejections in one registered view and Fern reached zero. The downstream compaction and render costs determine the practical value.

The evidence audit verified 10 fresh GPU workers and 0 reused workers. The highest admitted GPU reading was 0% and the lowest free memory at admission was 64%. Each worker required two consecutive readings at or below 35% at least two seconds apart. The source and dependency hashes are recorded in the machine-readable audit.

[Verified audit](qualification_evidence/phase187/phase187_traversal_1_audit.json).
