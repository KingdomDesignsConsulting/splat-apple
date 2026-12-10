# Projection fork preserves all six v4 derivative cases on Apple M4

The experimental projection fork matched current v4 RGB and all five world-gradient tensors bit for bit in Kitchen and Room with their captured loss and signed cotangents. Both forced-empty controls matched byte for byte and called the directional pullback zero times. The active paths called it once with exactly the expected Kitchen row 713 and Room rows 298 and 2209. The verifier also matched the original comparison arms against the retained Phase 375 arrays.

After all six exactness cases passed, five synchronized measured pairs per active case completed with no output drift.

| Scene and cotangent | Current v4 median | Fork median | Median paired fork/v4 |
| --- | ---: | ---: | ---: |
| Kitchen loss | 41.970 ms | 41.090 ms | 0.9810 |
| Kitchen signed | 41.717 ms | 40.870 ms | 0.9814 |
| Room loss | 9.921 ms | 9.306 ms | 0.9327 |
| Room signed | 10.106 ms | 9.199 ms | 0.9045 |

The paired ratios describe isolated synchronized VJPs. They correspond to roughly 2% less elapsed in Kitchen and 7–10% less in Room. The probe does not measure training-loop throughput. It read zero pixels and made zero optimizer updates. Both GPU admission samples were 0% under the original 15% ceiling. Minimum sampled free memory was 58%, peak allocator usage was 174,252,900 bytes and measured process RSS reached 251,904,000 bytes.

The fork removes the duplicate projection VJP in this experimental path. Its standalone fixed-gradient gate passed. This phase leaves the shipped backend and package untouched.

[Contract](PHASE381_PROJECTION_FORK_CONTRACT.md) · [Independent native archive readback](phase381_projection_fork_readback.json)
