# Phases 442–445 · Physical population and depth ties

[Contract and commands](PHASE441_445_RENDER_POPULATION_CONTRACT.md) at cf8a10bed5bc8333a17a61f8f48c7c6a882eca8f. These are rendering-only simulations of the same trained 4,096-row Room checkpoint. Each additional copy repeats all five rendering fields, including opacity. This changes the resulting image. The tests establish physical row handling and tie order on these cameras. They do not establish training at these populations.

The 17×17 compositing witness used 19 equal-depth rows and four tile lists. The native versus independent float64 maximum channel error was 9.42126 × 10⁻⁸ against 5 × 10⁻⁶. All 289 cutoff and 289 early-stop checks passed. The isolated installed consumer and checkout produced identical IDs and frames.

| Phase | Room case | Physical rows | Interactions | Adjacent depth ties |
| --- | ---: | ---: | ---: | ---: |
| 443 | 0 | 16384 | 590392 | 442794 |
| 443 | 1 | 16384 | 1252776 | 939582 |
| 443 | 2 | 16384 | 490624 | 367968 |
| 443 | 3 | 16384 | 872316 | 654237 |
| 444 | 0 | 49152 | 1771176 | 1623578 |
| 444 | 2 | 49152 | 1471872 | 1349216 |
| 445 | 2 | 57344 | 1717184 | 1594528 |

Both consumers rendered each listed camera once at original size and three times with the physical copies. All 56 frames across the two modes matched their required controls, including frame, decoded RGB, PNG and plan identities. The pinned observer checked membership, uniqueness and monotone tie ordering live. Retained plan digests support comparison. Full lists were not archived. Each worker also ran the tiny witness. Independent review checked origins, leases, gate and telemetry histories and source identities. No training or held-out reads. Maximum sampled active plus cache across the four phases 286069529 bytes. Keep all original ceilings.

| Private record | Receipt SHA-256 | Log SHA-256 | Script SHA-256 |
| --- | --- | --- | --- |
| phase442-population-cpu-20261214-093748.json | 99c2096ce55a778339e01d36911a64b63e7a561e771803271ad00f2552fdd7dc | bb3c55ca0a056bb19eff47f428b6bff8e30f47be3530259031b2ea573bfa384d | 2914fbae5194ee10de0f3527cf54efdae2727284686d8eaaf1c7c90f505c067e |
| phase443-population-cpu-20261214-095438.json | cf2afaf673f1ce1b20345a8a1852f7d4f3cf2669b8bc87e102c84cc21c87f9b7 | fdc006be7fdf560522f4d649b54db89151aaa35b4a26c54eff01d389e4f46ebc | 6c4d1f49e26ba66fafd4286431187cbe98b1d7d5d71fdda70f002101d9581958 |
| phase444-population-cpu-20261214-095715.json | b82492ed14b3f5930eb0ab83ee1839fe6caa9c01a29652c94f40d7c21698fbcc | da29e47ca9c6c2ae82ab4478c8cb4c1b6dc595149ea5051c25eb0d36586ce9a2 | 2ad10eb7031aa97852aff3e89d2dfd88544c1811a4dcb5602fef9d0c11591351 |
| phase445-population-cpu-20261214-095952.json | a2a55b79eefaf953542e98d1c469973c549d5e0bd2beddb7309caf313873a715 | 7fb7ab8b2934f9437db5b64b17a4fc3b16a18645cc675fae0c7465839d8752c3 | c7bf709896efaad8ef6103a4dc9b7f5dfd9525c68d56e6c92947532e0e96bc98 |

### phase442-population-20261214-095236.json

123 source entries, 2 fresh worker(s), 0 reused. GPU readings in order by worker (%) 12/13, 14/16/16/14/14. Free memory at admission (%) 58/59. Minimum observed free 58%. Sampled active plus cache maximum 7815 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | 0bba373cbbf75dc2bfcdd9730ecaa787c369424ad2d1a38de3675d5749520a56 |
| Commands | 3f15b7a901cc7775d4812a385e5c55b3e9808af9ac45772e15af89c1d5d6eab3 |
| Log | 62fe4a7566323ec3784b0a55ba41de3c98433d83a8fd43ed36b2db2ea33ea6cb |
| Manifest | 252e3680144cb34f2b98ac0344705593ba1e9fe91502c2afc4fab1f934536af9 |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

### phase443-population-20261214-095505.json

123 source entries, 2 fresh worker(s), 0 reused. GPU readings in order by worker (%) 12/25/24/15/16/13/13, 15/23/12/13. Free memory at admission (%) 59/59. Minimum observed free 57%. Sampled active plus cache maximum 286069529 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | 16374936559a02b9012337a9274fd357e7d0fd64ddc91377bfa064d5fe5c4cf1 |
| Commands | 3f9b315d95b4de3dd4c931c8094eb1ba2a958786a17bfbbb372fb2b3adde9e7f |
| Log | 7160404413f3cedddc0ea236b3bd0fdab7df325415d8a6d669bd7fe5420cd360 |
| Manifest | e6d1268a3fdcd860ccbf8f2e40e8c6738c8529f3e04a94d94139d8b3957d9a56 |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

### phase444-population-20261214-095742.json

123 source entries, 2 fresh worker(s), 0 reused. GPU readings in order by worker (%) 0/23/12/17/27/21/13/13, 14/13. Free memory at admission (%) 59/59. Minimum observed free 57%. Sampled active plus cache maximum 253874841 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | 1dbdefba44ddb578bf9ef158d67189f08c9d409c1d5c6cb2aefde5691034e309 |
| Commands | 86df07e089d33becde69804ff3ff3e6b14f14b826dd24b582f514ec480f8f936 |
| Log | 01747ac99cc0f18f1a7028b05a5e6d5145d811f13e3b798cd44df105b49e98ab |
| Manifest | 16e1e87002e0212aed7b672a6826ae6b1ad33fa73d583da460d8ee7f45795e55 |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

### phase445-population-20261214-100017.json

123 source entries, 2 fresh worker(s), 0 reused. GPU readings in order by worker (%) 12/0, 26/28/13/12. Free memory at admission (%) 60/60. Minimum observed free 59%. Sampled active plus cache maximum 161444505 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | b7763a13757871ae481b6b3680d520f9cbf67a4fec099b29c493f12b602915bd |
| Commands | 36a52fcc81ce28860b9a46a9968f38b0168821cc7b1f88eca4f003ef30646c6a |
| Log | 0faee7c3c0a1978e42cb02fb74fd200d7f2167b6717ec966b8296c95fa37b2b8 |
| Manifest | 695474731b63f8bd46998808b8b84f8679575f113367bdf02977cabb1ea64a3f |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

## Decisions

- 442 · PASS. Advance after the tiny oracle and stable ordering checks.
- 443 · PASS. Four physical copies passed all four cases.
- 444 · PASS. Twelve copies passed both native raster controls.
- 445 · PASS. Fourteen copies passed case 2 only. Keep density and scale claims bounded.
