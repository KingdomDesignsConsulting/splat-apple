# Phase 232 tile-pipeline attribution

Phase 230 projects and classifies visibility, constructs per-Gaussian rectangle counts, scans counts, reads the last count, emits row-major tile IDs, creates stable depth keys, sorts, forms tile offsets, gathers contributors and invokes the projected Metal compositor. Its first-order VJP consumes the same list.

The synchronized profile independently materializes intermediate arrays. Medians use two post-warm-up samples. Projection includes visibility. The overlap scalar is evaluated before timing its host read. Fill materialization includes output allocation and scheduling, so the hardware allocation latency remains unisolated. The VJP probe recomputes forward work. The columns are diagnostics and cannot be summed into complete-step latency. The profile compares its sorted IDs and offsets exactly with the frozen planner.

| Fixture | Camera index | Population | Visible | Interactions | Maximum tile occupancy | Project ms | Count ms | Scan ms | Count scalar ms | Scalar host ms | Fill plus allocation ms | Key ms | Sort ms | Offset ms | Gather ms | Composite ms | Composite+VJP ms | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4096x256x256 s0.035 | 0 | 4096 | 4096 | 19036 | 434 | 2.503 | 0.473 | 0.289 | 0.154 | 0.001 | 0.260 | 0.348 | 0.401 | 0.444 | 0.176 | 0.621 | 2.820 | 3.86 |
| 4096x256x256 s0.035 | 2 | 4096 | 4096 | 19098 | 431 | 1.532 | 0.361 | 0.183 | 0.163 | 0.001 | 0.171 | 0.252 | 0.300 | 0.238 | 0.166 | 0.615 | 2.776 | 3.86 |
| 4096x128x128 s0.14 | 0 | 4096 | 4096 | 42354 | 2866 | 1.449 | 0.532 | 0.197 | 0.284 | 0.001 | 0.311 | 0.604 | 0.415 | 0.251 | 0.553 | 0.855 | 2.332 | 4.58 |
| 4096x128x128 s0.14 | 2 | 4096 | 4096 | 42445 | 2847 | 1.104 | 0.365 | 0.168 | 0.155 | 0.000 | 0.158 | 0.237 | 0.297 | 0.213 | 0.170 | 0.510 | 2.165 | 4.58 |
| 4096x128x128 s0.3 | 0 | 4096 | 4096 | 121782 | 4096 | 1.538 | 0.673 | 0.212 | 0.312 | 0.001 | 0.236 | 0.463 | 0.487 | 0.245 | 0.227 | 0.903 | 3.370 | 10.88 |
| 4096x128x128 s0.3 | 2 | 4096 | 4096 | 121779 | 4096 | 1.176 | 0.574 | 0.179 | 0.166 | 0.001 | 0.185 | 0.268 | 0.442 | 0.235 | 0.209 | 1.006 | 3.257 | 10.88 |
| 25000x256x256 s0.025 | 0 | 25000 | 25000 | 86324 | 1834 | 4.458 | 0.980 | 0.201 | 0.159 | 0.001 | 0.165 | 0.275 | 0.368 | 0.232 | 0.181 | 1.194 | 5.319 | 12.94 |
| 25000x256x256 s0.025 | 2 | 25000 | 25000 | 86233 | 1846 | 3.572 | 0.542 | 0.210 | 0.401 | 0.002 | 0.352 | 0.298 | 0.365 | 0.239 | 0.633 | 0.985 | 5.186 | 12.94 |
| fern 2048x128x96 | 0 | 2048 | 2048 | 3021 | 182 | 1.367 | 0.645 | 0.402 | 0.355 | 0.001 | 0.172 | 0.371 | 0.268 | 0.365 | 0.174 | 0.308 | 0.520 | 2.72 |
| fern 2048x128x96 | 10 | 2048 | 2048 | 2930 | 172 | 0.828 | 0.327 | 0.180 | 0.166 | 0.000 | 0.165 | 0.220 | 0.248 | 0.225 | 0.482 | 0.272 | 0.590 | 2.72 |
| bonsai 2048x128x96 | 0 | 2048 | 1867 | 17401 | 1020 | 1.670 | 0.512 | 0.203 | 0.167 | 0.001 | 0.169 | 0.236 | 0.275 | 0.221 | 0.315 | 0.766 | 2.173 | 3.89 |
| bonsai 2048x128x96 | 10 | 2048 | 1929 | 17325 | 1021 | 0.794 | 0.306 | 0.173 | 0.159 | 0.000 | 0.161 | 0.224 | 0.317 | 0.518 | 0.167 | 0.446 | 1.426 | 3.89 |

Allocated list capacity equals the measured interaction count. The raw evidence retains occupancy quantiles, allocated metadata bytes, fill submission, live allocation, cache and RSS for each camera sample. The unrelated Triangle Splatting benchmark has a different renderer and is not used as a Gaussian latency control.

[Audited evidence](qualification_evidence/phase231_260/phase232_foundation_1_audited.json)
