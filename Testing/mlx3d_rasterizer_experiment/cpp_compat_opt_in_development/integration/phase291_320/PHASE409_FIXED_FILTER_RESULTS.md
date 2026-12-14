# Phase 409 · Exact forward filter screen

P409-R independently verified the [fixed 11-tap filter witness](PHASE409_FIXED_FILTER_CONTRACT.md) at 3798ed114b6c1652dbf9194d606f593acbc2bdc4 after [loss led the subgroup profiles](PHASE407_408_SUBGROUP_PROFILE_RESULTS.md). CPU preflight 2db2630ed697ae6bfcba4f3c34b0714a68d23fdd536d25e314e79ba576c71483 checked 59 sources. The M4 worker used the same pinned environment as Phase 407.

Both 640 × 480 and 384 × 256 passed ordinary, signed and zero-interior border inputs. Each input compared the horizontal axis and then the vertical axis on the stock horizontal result. All 12 comparisons were finite and byte-exact. The reviewer regenerated all six input hashes. The separate-rounding diagnostic was unnecessary.

Candidate SHA-256 6999fc300439945289de02bcf27962a213e30ee6340f39a62c0e02bb1a8cbdf4, derived forward-only source ec4c95fd6f0bd652c5074d1c44d90f5f38df98d4dd2382017798b1168198e09c and Gaussian window de4db4c4d2d73cb2deb256242646092adab1ba9be1ae5927258e9c5c09f77db1. Private independent audit script efa2e390a6b348a98abf7557bf71ff061e10ac015d1bffff8a61c94615307fed.

Advance to paired complete-step qualification on both scenes with identical subgroup kernels and the original compact pullback. This synthetic screen did not measure training behavior or speed.

### Phase 409 · phase409-filter-20261214-080043

Admission readings in percent were 7, 7. Free memory was 55% at admission and at least 55% across host samples. Peak sampled active plus cache was 97,321,324 bytes. 83 sources, one fresh worker, no reuse, lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | 7eb7f8d90230ac02c394875e7fb084181083a985ca57a96b5a3774e42da4298c |
| Log | a47f57fc26c43dff43467d5785ec9ae591bd89019fb99c19744cdb998c6a73fa |
| Command script | 15d4786950c845f1c8acb6f2c9ea1fcacbcafacffba74e0d82585cd80915d6dd |
| Manifest | 21694e5390c63697123445782e708340a986d2e7b86ec08f1dd555b67a15a23c |
| Runtime inventory | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |
