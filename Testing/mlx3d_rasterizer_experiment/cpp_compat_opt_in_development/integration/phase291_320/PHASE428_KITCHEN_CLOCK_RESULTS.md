# Phase 428 · Kitchen seed 20403 time to quality

[Frozen method and commands](PHASE426_430_KITCHEN_QUALITY_CONTRACT.md) at a4f642958cf9daa55fcf107c2d5bb81345462d9f. All six arms matched their 11 archived states. [Previously measured scores](PHASE426_KITCHEN_ORACLE_RESULTS.md) first satisfied PSNR ≥15.90999584 dB and SSIM ≥0.313983195 at step 240. No new evaluation images or interpolated crossing. A uses compact Phase 387 and B adds the Phase 409 forward change. Both retain Phase 401 subgroup tiles. No new adjoint in either arm.

| Pair | First | A to 240 s | B to 240 s | B/A | A training s | B training s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | compact | 20.717391 | 15.427479 | 0.744663 | 48.603139 | 37.656290 |
| 2 | fixed | 18.615980 | 17.323037 | 0.930547 | 45.673942 | 39.933498 |
| 3 | compact | 19.142910 | 14.258678 | 0.744854 | 44.907042 | 35.095592 |

Observed median ratio 0.744854. Paired spread 1.249621 against 1.10. Crossing spreads A/B 1.11288/1.21491. Total training spreads 1.08231/1.13785 against 1.15. Both paired spread and fixed-arm crossing spread missed their respective limits. The reversed pair had the largest ratio on each seed. Order and pair position are confounded. No successful pair was repeated. Independent verification checked the ordered dependency chain and resource samples. Training seconds exclude the prescribed pauses and differ slightly from timestamps at the last grid point.

| Private record | Receipt SHA-256 | Log SHA-256 | Script SHA-256 |
| --- | --- | --- | --- |
| quality-20261214-091948-20403-p1-cpu.json | 31ce2a489578840d98a8401346516670d526c489268a10353bb624f90ec30be5 | — | — |
| quality-20261214-091948-20403-p2-20261214-093738-cpu.json | 0efdc32b07e6c16773c47e5502a48b851257e1b4c08295813842b386ad0215d3 | 239f089ad04b0c76d88f41d164db8bb933bdb7299c7a889af46329da9f90dc94 | dd875fb3ab413288895a838e4f30c44c413b3ecbdff472b42d131e9637c756a3 |
| quality-20261214-091948-20403-p3-20261214-094201-cpu.json | 04bbd5d6f6e52ef0173e1c50996e8c3b572cdec18910802c96a382a9ea8f23bd | 2d16e8aadc2a44de31814f12333c5f72e597c71ffc98c5f2c5494735b575a04c | 86ba9a49afeb6b8471140de0c997aa8a57e2dd3a8780e707b22e5c945224e2c4 |

### quality-20261214-091948-20403-p1-20261214-093502.json

122 source entries, 2 fresh worker(s), 0 reused. GPU readings in order by worker (%) 7/11, 9/10. Free memory at admission (%) 57/57. Minimum observed free 38%. Sampled active plus cache maximum 6558464180 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | 9ac1db23a32323da444a2e2e1206cdb30169966987126954cad8f3dea20d9321 |
| Commands | c06978c9ad19f149c900f122a77e4480e63a5ba9eaf7ce20cd8b23e5a117c5b7 |
| Log | 4dba0a3084c0c4c49e614faf8c84c01209762c741cf70faf610545a3c85e985d |
| Manifest | 63cb48ce786ea8dbcb0e250616c4e36f18270d3a990f3169aba35b6608968f8e |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

### quality-20261214-091948-20403-p2-20261214-093748.json

122 source entries, 2 fresh worker(s), 0 reused. GPU readings in order by worker (%) 20/19/19/19/18/11/17/13/0, 9/18/22/23/10/19/9/15. Free memory at admission (%) 55/56. Minimum observed free 42%. Sampled active plus cache maximum 6536774184 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | cca55995f28902411123322444a56e7156e7e141fc653180d5da73e37b61a922 |
| Commands | 9811a7ef5d9baafcb8bae8553708a7a613225402b7628a70ea5859a17b9a587e |
| Log | 6fc16671ff1ab76479a5f68817692d5cf65d38f41242bbc8bfc77627398b3796 |
| Manifest | bc5a855245e752b8c72237a963377f3454f56296556732b459f4c8f81bad8afc |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

### quality-20261214-091948-20403-p3-20261214-094215.json

122 source entries, 2 fresh worker(s), 0 reused. GPU readings in order by worker (%) 3/0, 0/0. Free memory at admission (%) 56/56. Minimum observed free 43%. Sampled active plus cache maximum 6479542212 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | 1d5a43637ceb474a8441c8b5bb0097f7714b12823bab2829b492e8da43cfb8f4 |
| Commands | 4e2b312928890690cb3eec652e844a3919a12625b8c31ce225e08eef448bb9ab |
| Log | 07cdd6f03a14774fcecba72be479781a59888cde903d89e43eca1a1a708114e4 |
| Manifest | 69c904eb610946463f5139f4e5584ede2e4098d5b7e37141a20e37c4356eb291 |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

## Decisions

- 428 · EXACT PASS · TIMING INCOMPLETE. Withhold the speed claim on the second seed too. Preserve scores and timings for diagnostics.
