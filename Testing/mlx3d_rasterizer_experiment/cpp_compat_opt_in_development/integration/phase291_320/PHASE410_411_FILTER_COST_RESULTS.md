# Phase 410 Kitchen and Phase 411 Room · Integrated filter decision

Phases 407–411 identified loss and image VJP as the leading cost and qualified an experimental 11-tap forward filter on four fixed M4 states. Median paired complete-step time fell 20.87% to 30.06% with exact checkpoints. P410-R independently recomputed all 48 measured pairs. The lead accepts the candidate for sustained qualification only. Keep the installed Phase 404 wheel and compact control unchanged.

## Results

[Paired contract and reproduction](PHASE410_411_FILTER_COST_CONTRACT.md) frozen at 033e895e19fd051a7c622c4635e5a4b51e953ea6. Both arms used the same Phase 401 subgroup renderer. The control used Phase 387 compact loss. The candidate replaced only the forward convolutions with the [Phase 409 filter](PHASE409_FIXED_FILTER_RESULTS.md) and retained the original three-lane pullback. Phase 383 fixed states, Kitchen seed 36901 and Room seed 38001. Apple M4 with 24 GiB, macOS 26.7.3 arm64, Python 3.13.15, MLX and MLX-Metal 0.32.4, MLX3D 0.3.0.

| State | Control median ms | Candidate median ms | Median paired ratio | Paired p90 | Time reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kitchen active | 65.887 | 51.940 | 0.785162 | 0.800211 | 21.48% |
| Kitchen ordinary | 65.920 | 52.266 | 0.791278 | 0.813134 | 20.87% |
| Room active | 19.777 | 15.301 | 0.783656 | 0.942202 | 21.63% |
| Room ordinary | 16.632 | 11.947 | 0.699433 | 0.759681 | 30.06% |

Each state passed the predeclared median ratio ≤0.98. Reductions use the median of 12 individual candidate/control ratios after two warm pairs with alternating order. Dividing the displayed arm medians gives a different statistic. The active Room p90 of 0.9422 shows a smaller benefit in slower pairs. These synchronized update clocks exclude provisioning and state restoration.

Both the isolated and training image cotangents, loss, corrected RGB, five parameter gradients, optimizer state, all 19 tensors, headers and complete checkpoint bytes matched. Each scene recorded 60 subgroup factory calls and 112 paired allocator reads. All timed outputs matched. No raw, development or final image reads. Clean thermal checks, four-second settling and lease closure verified. The 6 GiB cache, 13 GiB observational ceiling and two-million interaction and replay limits stayed in force.

## Five-phase review and next decision

1. [Phases 407–408](PHASE407_408_SUBGROUP_PROFILE_RESULTS.md) routed both scenes to loss after the subgroup change. The [three earlier admission attempts](PHASE407_ADMISSION_READBACK.md) remain incomplete. Quiet-window retries used the unchanged 15% gate.
2. Phase 409 matched 12 synthetic axis comparisons. Phases 410–411 passed both numerical and full-step gates. Do not combine these ratios with historical timing gains or infer sustained training speed, restart fidelity, quality or installed behavior.
3. Next freeze a sustained Kitchen comparison and cold restart against the subgroup control, then verify Room recovery before considering a separate private wheel. Preserve the existing five-edit, two-wrap and exact checkpoint gates, with new evidence for the changed implementation. No later worker is queued. Room scoring remains blocked at 14/15 development poses with 41 final views sealed.

## Private evidence

Retain scripts, logs, manifests, isolated receipts and checkpoints under results/phase291-320. Both 64-source CPU preflights passed, Kitchen 559bb74b1da64a4a356c2c9f8614c402ec11f2995bd58c1f52f0d6ee55221d0f and Room e3b2fc54730b95f6c98412d09dba93e390ad7b35788c7fd6f9fb26bd5904cabc. Independent readback script SHA-256 f7ab378ec8e3ff7a70f17fa662d16dfaa39f5b6185abd6fb599a238b0b40f721.

### Phase 410 · phase410-kitchen-20261214-080240

Admission readings in percent were 13, 14. Free memory was 56% at admission and at least 53% across host samples. Peak sampled active plus cache was 606,104,380 bytes. 88 sources, one fresh worker, no reuse, lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | 8f4dbacda5b503c9c06800db36e50aca4f6ac4124149ed47c9dfba11c49d713a |
| Log | 77a356cfb177c1fa047039ad07368b43eb234f3f6c3db4f903e9692988455f4e |
| Command script | 50174f07271735222c162f0b79386b68262ecc3bf8944576395e6493cae677ad |
| Manifest | b95e164a5367741a19d9a5abe9ab09aede5cfa5e08328be872624b8ac6ad0036 |
| Runtime inventory | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

### Phase 411 · phase411-room-20261214-080240

Admission readings in percent were 5, 7. Free memory was 56% at admission and at least 55% across host samples. Peak sampled active plus cache was 136,753,350 bytes. 88 sources, one fresh worker, no reuse, lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | 630d0f055066f6d2bc5232924b3fdcd4825fbcb37aae46d73c81a915fcead1b2 |
| Log | 541af73ed42fb5beae9de5a577169fcd92b01af8e1c37579ff5070830373780e |
| Command script | 51f61b0f91181ea74d715b65083e3a39cec10dd904ebc2f82ea2f70f170407c5 |
| Manifest | 3332b2dcf234a455b8e3322ee9c008ad6759def0e582db1a035318205269dff5 |
| Runtime inventory | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |
