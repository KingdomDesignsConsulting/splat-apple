# Phase 450 · Matched allocator and process memory

[Frozen method](PHASE446_450_ADJOINT_CONTRACT.md) at dd52d1dfbf8fc806792a8892134263c8d5c6f9fe. CPU-only readback of the four complete groups. Independent verification replayed 32 windows over 1,805 step matches and five metrics. The two incomplete starts were excluded. No extra GPU work. The memory receipt uses a silent command log.

## What changed

The highest simultaneous active plus cached allocation was 6,543,498,542 bytes (6.09 GiB), below the 13 GiB observational ceiling. Candidate-minus-control window medians for that sum varied in sign on both full pairs. The candidate's RSS high-water mark was higher in both pairs. Cold processes have different histories, so smaller early cache and RSS values do not establish savings from the implementation. No memory-efficiency claim.

All seven training processes configured and reconfirmed 6,442,450,944 bytes for the MLX cache. Observed cache alone was above that setting at 1,219 of 3,246 steps, all Kitchen. Maximum excess 55,921,947 bytes. The original training verifier checks the setting and separately observes the combined limit. It does not promise a hard instantaneous cache maximum. We retained the initial independent audit that applied a stricter sampled cache check. For context, a separate readback of Phase 412 found the same pattern in 1,194 samples and Phases 427–428 in 3,162 samples. No guard was loosened.

| Group | Control | Candidate | Steps per arm | Windows |
| --- | --- | --- | ---: | ---: |
| AB | Fixed forward | Adjoint | 600 | 10 |
| BA | Fixed forward | Adjoint | 600 | 10 |
| Kitchen suffix | Continuous adjoint | Cold adjoint | 481 | 9 |
| Room suffix | Continuous adjoint | Cold adjoint | 124 | 3 |

## Byte measurements

Each entry spans 60-step windows including any final partial window. Deltas are candidate minus control at the same step. Peak and RSS reflect process history. The private record retains per-window minimum, maximum and median differences.

| Comparison | Metric | Control maximum | Candidate maximum | Range of median differences |
| --- | --- | ---: | ---: | ---: |
| ab | active | 106283019 | 100974375 | -21832.5 to 958113.0 |
| ab | cache | 6498372891 | 6443383291 | -54401.0 to 342770.0 |
| ab | active + cache | 6543498542 | 6538919204 | -654125.0 to 1004163.5 |
| ab | peak | 494699390 | 494699390 | 0.0 to 0.0 |
| ab | rss | 254377984 | 270139392 | 14254080.0 to 15761408.0 |
| ba | active | 35077911 | 35127067 | -117864.0 to 16388.0 |
| ba | cache | 6495203797 | 6449456895 | -34026.5 to 122172.0 |
| ba | active + cache | 6529888460 | 6476756470 | -776298.5 to 753178.0 |
| ba | peak | 494699390 | 494699390 | 0.0 to 0.0 |
| ba | rss | 246956032 | 251494400 | 4538368.0 to 4538368.0 |
| Kitchen suffix | active | 100974375 | 103654199 | -1146251.0 to 16388 |
| Kitchen suffix | cache | 6443382871 | 6445074699 | -2360643889.0 to 53717.0 |
| Kitchen suffix | active + cache | 6538919204 | 6542907514 | -2361837503.0 to 58188.0 |
| Kitchen suffix | peak | 494699390 | 482784050 | -30588796.0 to -11915340.0 |
| Kitchen suffix | rss | 270139392 | 237600768 | -65699840.0 to -32538624.0 |
| Room suffix | active | 4465244 | 4482716 | 0.0 to 8192.0 |
| Room suffix | cache | 2247645084 | 1612842843 | -845100201.0 to -641306690.0 |
| Room suffix | active + cache | 2251773645 | 1616938635 | -845092009.0 to -641298498.0 |
| Room suffix | peak | 167786684 | 161986491 | -5800193.0 to -5800193.0 |
| Room suffix | rss | 189218816 | 180879360 | -32194560.0 to -9183232.0 |

Independent audit SHA-256 167ed37fc1049661281f455ef04fe39a640792db8a765c6e2e214dcbe43f4d9f.

| Private record | Receipt SHA-256 | Log SHA-256 | Script SHA-256 |
| --- | --- | --- | --- |
| phase450-cache-20261214-102945.json | a03e6ff774a0d2c3be4dcb65757879a6bd94d320e0666c894233adf5370b323b | 4f4f2809cdcdebdb4348193f4dbd27c9131770efcec4b78b99cbab4a0e201a93 | ff488a1be3f2bf8a0e881091ed162367d444754235a86abe6c0ba91f17f0c51a |
| phase450-memory-cpu-20261214-102927.json | fee3d12f21b354834a9771d15059fe3382265fe58b62a91a42422456ce4162de | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 | d061d42b3eb3969a5358065c3bbbc4b6349646bee21b5300a0f577f198347675 |


## Decisions

- 450 · PASS WITH CACHE OBSERVATION. Keep the existing configuration and observation ceiling. Retain the fixed-forward baseline pending consistent speed evidence.
