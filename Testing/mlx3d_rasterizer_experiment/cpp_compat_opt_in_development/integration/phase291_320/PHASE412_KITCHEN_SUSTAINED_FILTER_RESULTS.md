# Phase 412 · Sustained Kitchen fixed-filter comparison

The fixed filter reduced median paired instrumented training time by 19.30% on prepared Kitchen seed 20402. All frozen exactness, jitter and cost gates passed. [Frozen gates and reproduction](PHASE412_KITCHEN_SUSTAINED_FILTER_CONTRACT.md)

| Order | Compact seconds | Fixed seconds | Fixed / compact |
| --- | ---: | ---: | ---: |
| Compact first | 51.333664 | 40.485625 | 0.788676 |
| Fixed first | 47.625129 | 39.307765 | 0.825358 |

Median ratio 0.807017. Pair, compact and fixed spreads were 1.046510, 1.077869 and 1.029965. Both routes exclude the symmetric prefix capture pause. This clock excludes setup, cold recovery and preview.

Independent readback (p412r-native-083443.log) confirmed the four 600-step runs, 481-step cold continuation and corrected preview. All 2,881 updates used subgroup tiles. Each fixed axis ran 1,681 times. Phase 403 signed samples and edit traces matched. Phase 376 prefixes, final checkpoints and preview matched exactly. No held-out reads.

Preserved the [two initial admission stops](PHASE412_ADMISSION_READBACK.md) and the 083423 wrapper failure before supervision. That wrapper checked the old preflight against the new digest (log SHA-256 00d61fbd2b33d6e7f4be847f280c4ba512efeb6414e30a6bc2d9eba8201f7181). The fresh 083443 wrapper used the 083334 preflight.

## Evidence

Frozen source 2d767c9063639977699baf2eaa0e420af7d74955. Use the private results/phase291-320 collection, supervisor phase412-kitchen-20261214-083443.json and adjacent artifacts. The M4 has 24 GiB of unified memory, macOS 26.7.3 arm64, Python 3.13.15, MLX and MLX-Metal 0.32.4 and MLX3D 0.3.0.

| Private record | SHA-256 |
| --- | --- |
| CPU preflight | 7cd9afc708f89d3d1b9d3e22b02e72ccadfaedc514d2b83930639b60a8dc720b |
| Supervisor | cd22b48ac2547eff1526cf7879be332996809cb3f1c4b2037d97885b08a48a7f |
| Command script | a452ea768f5b6219ab2e9f5b242451ad93a8c3d1b294fad7f04ef7de0ad739c2 |
| Log | 095c368370367ec64788364c6c284562efb502e9dbc096dd2b80debe2022a8e8 |
| Manifest | 8cc78e75a948e0b45db3b1fb60745bbbafaed7e74bdd845d9d11d6191492ab66 |
| Runtime inventory | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

105 sources. 6 fresh worker(s), zero reuse. Admission readings by worker in percent were 19/18/27/0/0, 21/15/9, 21/9/9, 22/27/16/12/20/23/11/23/14/11, 9/15, 9/9. Free memory at admission in percent was 55/48/51/54/54/54. Minimum recorded free memory 32%. Largest recorded active plus cache 6,539,663,068 bytes. Thermal checks and four-second settling retained. Lease owner closed. No production default change or public artifact distribution.

## Decision

Proceed to checkout Room cold recovery. Keep the filter opt-in and retain the compact control.
