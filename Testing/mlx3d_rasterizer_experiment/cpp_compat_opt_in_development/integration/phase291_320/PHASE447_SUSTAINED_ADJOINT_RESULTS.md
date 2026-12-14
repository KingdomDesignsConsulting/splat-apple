# Phase 447 · Sustained Kitchen adjoint comparison

Use [campaign safeguards](CAMPAIGN_417_450.md) and the [frozen Phase 446–450 contract](PHASE446_450_ADJOINT_CONTRACT.md) at dd52d1dfbf8fc806792a8892134263c8d5c6f9fe. The qualified private dev414 installation remains unchanged. The input-gradient candidate is checkout-only. Preserve the Phase 390 installed renderer, original subgroup kernel, fixed-forward training control and all archived evidence. No promotion, public artifact, tag, quality-budget change or final image access.

Two [initial AB stops](PHASE447_ADMISSION_READBACK.md) occurred before the candidate worker. Ten minutes of observation outside the lease recorded 60 GPU readings up to 97%, at most four consecutive readings at or below 15%. The seven-reading observation target was a scheduling diagnostic. The actual admission requirement remained two consecutive readings ≤15% at least two seconds apart. Private log phase447-passive-20261214-100919.log SHA-256 9d3e9cd3c28185fddf762bbc359b2528313b8758b8d6014d802d0a5fc8d29635, script b286bd13d961ce7bed0973b2feb5f8f1a221bb69b284b50985cf0f9d9dac3594.

A new window measured 12% and 14% before the actual campaign. A fresh preflight reproduced the reviewed binding. The two complete pairs each used fresh workers and retained their own admission checks. The first independent resource audit added a cache-sample assertion beyond the frozen training verifier. Retain the original audit and the corrected readback. Each process configured and reconfirmed 6 GiB. Cache samples exceeded that setting in 1,007 of 2,400 observations. Maximum 6,498,372,891 bytes. The 13 GiB measured active plus cache ceiling held throughout. See the memory readback for separate treatment of these quantities.

| Order | Fixed seconds | Adjoint seconds | Adjoint / fixed |
| --- | ---: | ---: | ---: |
| Fixed then adjoint | 42.677472 | 34.795177 | 0.815305 |
| Adjoint then fixed | 39.858157 | 36.110530 | 0.905976 |

All four 600-step trajectories matched the authenticated seed 20402 traces and checkpoint bytes. Phase 409 forward and Phase 401 tiles ran throughout. Only the adjoint arm used Phase 423 descending accumulation. Independent clocks gave a median paired ratio 0.860641, arm spreads 1.070734 and 1.037803, but paired spread 1.111210 exceeded the 1.10 limit. No averaging across the failed gate or repeating complete groups. The instrumented clock excludes prefix capture and setup. Each completed CPU preflight below used the same command naming scheme and a silent log.

| Private record | Receipt SHA-256 | Log SHA-256 | Script SHA-256 |
| --- | --- | --- | --- |
| phase447-ab-cpu-20261214-101940.json | 42a0626ad9165b01eb9ea1d314612383c0e84caca5a6bdda570be77da489d4e8 | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 | d177c8e1d63c48e1de9a46e08dcf14a39809b8cc776545abb6c90657b7e857d9 |
| phase447-ba-cpu-20261214-102249.json | 737b05e073d423bfe64a91ef7453bf449524e632024493d3f8badc4a0bd5be31 | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 | ad1476eb2e4b933123806089574c994653ab74dbbe41b1bc38a90522c338d81a |

### phase447-ab-20261214-102012.json

146 source entries, 2 fresh worker(s), 0 reused. GPU readings in order by worker (%) 15/15, 19/16/0/18/15/15. Free memory at admission (%) 55/55. Minimum observed free 41%. Sampled active plus cache maximum 6543498542 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | a6719406f92d70f84c3b9ced49bc06ea4db87494ee04e5efd37b6c394debc2cc |
| Commands | e3925726f39934da8d55c67992d6392755ae8328eea6862c4aea2fcba2f78d11 |
| Log | bf8d80b486c5b5bebd9c4dc9a7bb6a736c0cf0d8f32713b324842d5e57ffb329 |
| Manifest | 172b6abb195ca7573c5984191edef3cab3eba8b62fc180de9a8160a81ad2fc15 |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

### phase447-ba-20261214-102303.json

146 source entries, 2 fresh worker(s), 0 reused. GPU readings in order by worker (%) 14/0, 17/12/13. Free memory at admission (%) 57/56. Minimum observed free 42%. Sampled active plus cache maximum 6529888460 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | 3e9e30e0d20a91129cb37f9e4482890bf924ac1b6a5ab6d1932ddc279c108450 |
| Commands | e7b4ebd5cbfc419d1879ff2800f90a7e302fa3dfc55c7595d6fe7956397dff25 |
| Log | b1d34b655ae9b012a094e75e31f1d9d5576d31f69784505a6c2fe8160b259182 |
| Manifest | 432b5ce237aec9407e5c3b780000cffd1dfd277cf7cfd1a6d9bb2e0ca0a7acc1 |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

## Decisions

- 447 · EXACT PASS · COST NOT ACCEPTED. Preserve the fixed-forward control. Exactness permits independent cold recovery. Do not claim a sustained speedup.
