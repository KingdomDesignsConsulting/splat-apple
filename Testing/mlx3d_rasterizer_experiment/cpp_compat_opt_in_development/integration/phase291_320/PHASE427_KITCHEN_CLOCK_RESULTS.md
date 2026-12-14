# Phase 427 · Kitchen seed 20402 time to quality

[Frozen method and commands](PHASE426_430_KITCHEN_QUALITY_CONTRACT.md) at a4f642958cf9daa55fcf107c2d5bb81345462d9f. All six arms matched their 11 archived states. [Previously measured scores](PHASE426_KITCHEN_ORACLE_RESULTS.md) first satisfied PSNR ≥15.87264849 dB and SSIM ≥0.312521147 at step 240. No new evaluation images or interpolated crossing. A uses compact Phase 387 and B adds the Phase 409 forward change. Both retain Phase 401 subgroup tiles. No new adjoint in either arm.

| Pair | First | A to 240 s | B to 240 s | B/A | A training s | B training s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | compact | 19.892782 | 14.762681 | 0.742112 | 46.970847 | 36.182669 |
| 2 | fixed | 18.445523 | 16.930704 | 0.917876 | 46.077321 | 39.043027 |
| 3 | compact | 20.430555 | 14.989085 | 0.733660 | 47.448895 | 36.789388 |

Observed median ratio 0.742112. Paired spread 1.251092 against 1.10. Crossing spreads A/B 1.10762/1.14686. Total training spreads 1.02977/1.07905 against 1.15. All three observed ratios favored the fixed filter. The spread blocks acceptance. A brief CPU check of historical renderer records took place during the third campaign launch window. Its effect on timing is unknown. No successful pair was repeated. Independent verification checked the ordered dependency chain and resource samples. Training seconds exclude the prescribed pauses and differ slightly from timestamps at the last grid point.

| Private record | Receipt SHA-256 | Log SHA-256 | Script SHA-256 |
| --- | --- | --- | --- |
| quality-20261214-091948-20402-p1-cpu.json | 25178144056fab7595fea6dc5b742eaf976416282963060a3e44c08b17da278a | — | — |
| quality-20261214-091948-20402-p2-20261214-092908-cpu.json | 358977758147e7e909d75bd593f52bf683a032391bcc14825e7fa4a907c92388 | 0b2292be2acef4257be5ec74fb2805353374fbf32ccd8b5c6d406ea8a1f871d6 | 9f7e5a7c181676e922ad0107f71485ff67ef905ea078e40983b17f0f8307ee2f |
| quality-20261214-091948-20402-p3-20261214-093209-cpu.json | 4d7c059ed444d80c499c70f3607378cf9967feeceef28e40e851a5e82d5140bf | 3d6363f89581a8e51a4274ed182eb04c11cffa1877ceeec3e9eb87fb61d09971 | 3ef2752ba206d3d6b5945a5a634dbee4a9dab53c6fbcc5b8e37faa1ac0ed9f6a |

### quality-20261214-091948-20402-p1-20261214-092651.json

122 source entries, 2 fresh worker(s), 0 reused. GPU readings in order by worker (%) 8/11, 6/6. Free memory at admission (%) 61/58. Minimum observed free 44%. Sampled active plus cache maximum 6529352796 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | a30a69563ea8bfaec487fe4a4102c6c703ea534c6141787e76aba47a816b69cc |
| Commands | c3423f86598f9c41f65952fb8360cab598f22c441f4e97a8c851193b9344d43f |
| Log | 13f3019da2f28e42a5213791c801d609e66a35e93e5598fe9b43dd71512b9285 |
| Manifest | 518042e7aa21134d2dc15fdf755f59ee9870600f1a64ec7bdbaddbcb63f6b356 |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

### quality-20261214-091948-20402-p2-20261214-092917.json

122 source entries, 2 fresh worker(s), 0 reused. GPU readings in order by worker (%) 8/23/13/9, 26/8/8. Free memory at admission (%) 58/57. Minimum observed free 45%. Sampled active plus cache maximum 6521283700 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | bdd53975880f74b320193dd0a1313da7b5d758fac21c2c5933e6c28799d8ff52 |
| Commands | 007caa0d4e97c4a9eccc245ddf56ca269edc76e0a4cdec0515e759a34f7c6342 |
| Log | 0f255fd7064c2faa548bd2bd88474df7260e87bc32e981723a89eca151362d23 |
| Manifest | 43051e458ef311ef02205a79c54d98cb4a84de89b8686560a46941edb698d88f |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

### quality-20261214-091948-20402-p3-20261214-093223.json

122 source entries, 2 fresh worker(s), 0 reused. GPU readings in order by worker (%) 19/8/9, 10/8. Free memory at admission (%) 57/57. Minimum observed free 43%. Sampled active plus cache maximum 6565469674 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | ac77badd3146dce1f5a5c547d63647e31bc2cd283da26158f12105dc16d991ed |
| Commands | 5de24d468221609f9b0b5201b10185cadcc9aa43c2bd6fca32ecc0af7c4846ff |
| Log | 63e59cc17cd5b011226d2c03edc240775f6a569f1725bf467aee5fd790c38895 |
| Manifest | 43b38f1d5f681bc2ef3ee63ce3e7729d76809079e1992b3b11c8da8ad94250ee |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

## Decisions

- 427 · EXACT PASS · TIMING INCOMPLETE. Withhold the speed claim. Retain all three pairs for budget diagnostics.
