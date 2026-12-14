# Phase 419 · Kitchen backward breakdown

[Method and commands](PHASE419_FIXED_RASTER_PROFILE_CONTRACT.md) at 1935c468909f11bc4e5402055b28b5119b4729db. Exact Phase 417 checkpoints, gradients, dispatch and detached cotangents on both states. The tile stage led key sort by 7.83× and 7.31×. No clamped fallback in these states. Median / p90 in milliseconds from 12 full updates and five fenced diagnostics per state. Fenced stages overlap.

| Kitchen | Complete | Factors | Tiles | Sort | Reduce |
| --- | ---: | ---: | ---: | ---: | ---: |
| active | 57.216 / 59.605 | 0.211 / 0.216 | 19.183 / 19.415 | 2.451 / 3.081 | 1.713 / 1.911 |
| ordinary | 54.017 / 54.676 | 0.204 / 0.212 | 20.737 / 22.282 | 2.837 / 2.873 | 1.980 / 2.183 |

Retained phase419-kitchen-20261214-091436.json (INCOMPLETE, 0 executed). GPU admission did not obtain two consecutive readings at or below 15%. GPU % 18/9/18/10/17/17/16/21/18/28/19/22. Lease events acquired, owner_closed. SHA-256 c3ab467c9197b7738f6e6aa8ea0ef6982bdc33210647bb4b7637e8832db167c0, log 80ca1daaac6a72a489297f8e428babd69bb5acb3e05bc51abeba43aabecd02c6.

CPU preflight 091344 SHA-256 4b07f1fb7c3614e28c5ebac930291df37a767b15f7e22a1ebce79aa8e2910f48. Independent audit 324376f46285128449a3424679f7acc21d2ee2966f25e47c476fc69d11d96b51.

### phase419-kitchen-20261214-091628.json

94 source entries, 1 fresh worker(s), 0 reused. GPU readings in order by worker (%) 20/13/12. Free memory at admission (%) 60. Minimum observed free 57%. Sampled active plus cache maximum 656121328 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | e997826ee9ff7b66901edf6d7a554841812068eedf4e2d85cba8ada9c8c503cf |
| Commands | 0f6635a669ad5b59754c58c6bf9d926b2152e5546ad2d30becf5fcf9f74f98f8 |
| Log | f819cc76dbd631ce38b94c8427168ac1f1b2512fd4b79b497b7440778e16af6d |
| Manifest | 76900376c62e8e26bd6122f603d442f85d233b7e2b675110cd95bdf7d85754d0 |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

## Decisions

- 419 · PASS. Test alternating subtotal buffers in the tile kernel. Retain order and prove partials before timing.
