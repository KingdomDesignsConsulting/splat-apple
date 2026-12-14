# Phases 437–440 · Installed mixed-scene endurance

[Frozen method and commands](PHASE436_440_RENDERER_CONTRACT.md) at 021297f052be6c8e432ca833c2b638b9300c13ee. Three isolated consumers of the unchanged Phase 390 wheel matched all 12,288 float and decoded frames, interaction counts and the first PNG per case against Phase 394. Each fresh process used 4,096-row training endpoints and 33 host probes. Highest interaction count 1,628,067. No input or evaluation images. All 96 windows independently recomputed.

| Phase | Schedule | Frames | Switches | CLI seconds | Sampled active + cache max bytes | RSS bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 437 | Four alternating | 4096 | 4095 | 61.978 | 200138026 | 309002240 |
| 438 | Eight alternating | 4096 | 4095 | 64.529 | 371965226 | 294977536 |
| 439 | Eight grouped | 4096 | 1 | 66.179 | 366435626 | 313376768 |

Warm last/first window ratios across cases. Each case excludes its own first frame. The first window has 127 samples and each later window has 128.

| Phase | Windows | p50 ratio | p95 ratio | Median active + cache ratio |
| --- | ---: | ---: | ---: | ---: |
| 437 | 32 | 1.00616–1.02064 | 0.96168–1.12051 | 1.00000–1.00000 |
| 438 | 32 | 0.98872–1.01690 | 0.90815–1.00866 | 1.00000–1.00000 |
| 439 | 32 | 0.96573–1.00211 | 0.89492–1.02720 | 1.00000–1.00000 |

One Phase 438 case had strictly increasing window medians. No p95 series rose strictly. Single runs do not establish a causal effect of switching or a long-term memory guarantee.

| Private record | Receipt SHA-256 | Log SHA-256 | Script SHA-256 |
| --- | --- | --- | --- |
| phase437-renderer-cpu-20261214-093451.json | dd68be9d920ee02e22fcb6187467b9180c4dfe23fd5a8220ac5fde37c4e1655c | 322816d3fc1bfc65021155ae703104dd7acad0789e582dd21842520756acfa0d | ca8691c302d6f5554a04391d29baa1b91ef31522a82c44068360f4cde07bee21 |
| phase438-renderer-cpu-20261214-094623.json | 71a6f79018435654a8d88bffdcceed56feb0899ebdb7b6709c9e9f1d710f9900 | 384a86f29696e062a530d9bf67c82188a329e63c1fdc594fa5059617a8c758ce | 1f4bba2a49edfbb6c1551720851a5f7429cc11fdb04c9f697b3561a3aa5e367e |
| phase439-renderer-cpu-20261214-094920.json | 73c57410132d8478f1ae6a157e08dc3b7978d1be407d7b7f1cc9cdd697604734 | 7c6330ee31def6d2d96aea9b10e2b04fe6457e26121fd8138aaab76c33c26328 | 3bc5f980a442462f043fd83c991cf35e5e897828bb64c6803da3a7571071667b |
| phase440-renderer-drift-20261214-095242.json | cc1a05d7eef45898ee1e0a702b591efcd77d71cbe74ee50daef2079e2af5688f | ed47c3881edbe9bd1b5c27408b0c62b4a291580c35a277d81f0d970b7236249f | c410da136bbc85c7c8217d4e7561730954640916f8eff6ac259dfc3d183884ab |

### phase437-renderer-20261214-094436.json

121 source entries, 1 fresh worker(s), 0 reused. GPU readings in order by worker (%) 0/0. Free memory at admission (%) 56. Minimum observed free 55%. Sampled active plus cache maximum 200138026 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | 7ccfb7fbcb4ad995a1cb13c106efe170405a7ec237cdd5c3ecb43c06f134a50f |
| Commands | 2ee8efca08d5955b2e93a863b1e8256be027c5e07fca3c71dcc0114575d62b32 |
| Log | 3d5f7bdc50ec9e3497bd1f0560fab15719dff488680b41ed8d5958ad6b605a4f |
| Manifest | 03d37eb9a7b254b6c67541222a0962069f64850573063c95c38691005d31050a |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

### phase438-renderer-20261214-094644.json

121 source entries, 1 fresh worker(s), 0 reused. GPU readings in order by worker (%) 13/18/15/16/23/16/13/13. Free memory at admission (%) 57. Minimum observed free 51%. Sampled active plus cache maximum 371965226 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | 9ffbc8cb82c4eca6cd9190b2db2e1278c8775e6886d91c96e8ec98fc916778c9 |
| Commands | 60dac1afa65dfa09824bf9aa6d1cfd6ffa647d47eb44b823de76fc930917c16b |
| Log | d29d1c5dd09b0dcd868737b2388942b9edf936ffc6ed97844581966a2eec1210 |
| Manifest | 1511b40322cd65a8af8fe6074d2413e38eae1a2c6f9cc758222ae42d2efff60e |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

### phase439-renderer-20261214-094943.json

121 source entries, 1 fresh worker(s), 0 reused. GPU readings in order by worker (%) 11/16/12/16/18/16/14/16/15/14. Free memory at admission (%) 57. Minimum observed free 55%. Sampled active plus cache maximum 366435626 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | cdbfcc7518bb9a80061150cc07950f54fcbd3e88735a97203485f5b9b82e64dc |
| Commands | bf7b5cef7ca93601bf28c74fe52dd285e4f2b1d13da417c2ffc60262576ca0de |
| Log | b5d99a8a8a7643fb76aa5bbb4034b94fae6bf04a0b8b7a81f34a3ff4dcf12777 |
| Manifest | 8ce587aa57892fc2a745256b6736a699516858684b4be9622bf719a805d30ddd |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

## Decisions

- 437 · PASS. Preserve the four-case 4,096-frame duration control.
- 438 · PASS. Eight alternating cases passed the same duration.
- 439 · PASS. Grouping by scene preserved the same eight cases.
- 440 · DIAGNOSTIC PASS. No increase in early-to-late median live plus cache in any case series. Limit conclusions to these schedules.
