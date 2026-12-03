# Phase 190 final architectural qualification

Keep Phase 155 (c9e7c1aaa024260b423a4203ffbaf91d90d3294d) as the recommended experimental M4 forward renderer. The original release (006330276a6e6737cea22f7bdd2ce5e21c2286e8) remains conditionally ready within its measured forward-rendering scope.

| Fresh contract target | Original API checks | Status |
|---|---:|---|
| adapter | 65 | PASS |
| phase155 | 65 | PASS |

[Fresh final contract audit](qualification_evidence/phase190/phase190_contracts_1_audit.json).

Fresh work evaluated the extended dense QHD lifecycle, counted actual radix dispatches at matched reserves, replayed reconstructed-scene motion and resolution changes, exercised preflight overflow and failure recovery, and measured stable compaction and exact culling. The preceding phase reports contain the exact matrices and resource observations.

Retained source-identical evidence covers five native dispatch boundaries, 396 stable-sort fixtures, loader and legacy isolation, small and varied Full HD/QHD workloads, the prior long session and scalability checks, and the Phase 170 local forward wheel. Those historical campaigns retain their 30% admission threshold. [Phase 170 release qualification](PHASE170_FINAL_FORWARD_RENDERER_RELEASE_DECISION.md) · [Phase 180 architecture qualification](PHASE180_ARCHITECTURAL_INTEGRATION_AND_QUALIFICATION.md).

## Integration disposition

Phase 182 remains a transition experiment. Phase 185 qualified budget and failure recovery and rejected the bounded count reduction as a performance replacement. Phase 180 budget and replay tooling remains optional.

Exact culling qualified as an experiment. Renderer integration is rejected on measured end-to-end cost. The behind-camera stress runs were slower than Phase 155 in both blocks, and the two reconstructed scenes used fallback throughout.

Keep Phase 155 as the selected experimental renderer. Keep the Phase 180 budgets and deterministic replay as independently opt-in tools.

Phase 155 SHA-256 is 313ce51b43a0eb41bc50e4931d8ba1b7ce517f1372f3fea9b526c26e9f8bd7dd. The exact Phase 182 SHA-256 is 4b9e43ebb5ccbec17ede2d0dba3afdebacd298b88a40150664cfaa0df2008443. Protected host adapter SHA-256 is 2554ff81b3ae12a40a1b7cc07b6cb79769dc0c4036216cf3bf6e8e91ada6425e. Protected Fast SHA-256 is 56a2b0351f05eede765098267e2f9e114f40916136bcdd71a5fd4bbb91e31710. Pinned dependency inventory SHA-256 is c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa.

Production integration remains conditional for the measured forward scope. Keep the qualified original defaults and Phase 170 local wheel disposition. PR #1 remains draft and unmerged.
