# Phase 407 admission readback

The pre-launch inventory detected concurrent Triangle testing. No lease was taken for that check. Preserve the original runner 965c239e86c5510013bc07e60d09c404de626462. The revised runner 3bad07ccb5877215a27a73c24d7d3621feb76cbf rejects those commands at admission and during periodic sample checks. CPU replay detected both actual process records including unquoted paths with spaces. [Frozen commands and thresholds](PHASE407_408_SUBGROUP_PROFILE_CONTRACT.md).

The refreshed Kitchen CPU preflight e034a688cf1531f0557e9564abb6c57756945d6cce46977c2447c9d2e7f36688 and Room CPU preflight 108a4b3c48b0010093a8518800e6cae182784d4136980ff44769139b3aac218e passed. P407-R independently checked the 80-source manifests, CPU job identities, admission spacing, hashes and owner closure. All three attempts ended INCOMPLETE before dispatch. Only four of 36 samples were at or below 15%, all isolated. There is no timing or numerical outcome from these attempts.

| UTC run | Supervisor SHA-256 | Log SHA-256 |
| --- | --- | --- |
| 20261214-074946 | 889ef0804dcf6ca85edbc59b056c0bbeb138dae474e989eeb316c8e1cdf2e2b7 | 92aca72f8c44fcef9073fb27c2678be411ceee02ba4ba54da6ff3292fb7d372e |
| 20261214-075150 | dbc722fc7ff8c5622e6382303d51f852fc228573a617371a208f323460054faa | 0686254cf43408838a5aa63071707eabb1bd64775569ffdd006b94e8dc5e4c4b |
| 20261214-075406 | 667fe70fdb4603d35a48c009eb3f8eef2fa817fdacd4ef5536f0043c207620b2 | 08cd5b0448f25fcf4b3cc08bc213e7508e84117385b027bdb18d1606a6639a83 |

Readings in order were 8/23/26/30/0/19/22/15/18/20/27/17, 19/30/23/25/17/30/22/19/23/18/22/25, and 24/22/23/19/24/22/23/9/23/20/21/19 percent. Keep the private commands and logs under results/phase291-320. Audit script SHA-256 4b82058fc596f3508969a84a411139e010d2d1c1c0feff8b7de68e0a7e7518df. Resume with fresh paths under the same admission policy when the shared machine is quieter.
