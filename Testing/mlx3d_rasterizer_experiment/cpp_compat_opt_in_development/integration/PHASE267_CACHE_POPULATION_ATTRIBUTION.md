# Phase 267 cache and population attribution

The diagnostic replayed the two matched Bonsai seeds without forcing edit decisions. Both objectives used identical initialization and camera order. Each worker recorded scores and selected stable IDs plus quality on either side of each edit. The extra evaluation calls make these diagnostic trajectories unsuitable for timing comparisons.

| Block | First edit-ID divergence | Shared clones | Shared splits | Shared prunes |
|---|---:|---:|---:|---:|
| 0 | 120 | 33 | 95 | 78 |
| 1 | 120 | 34 | 94 | 85 |

The first 120-step selection already differs in each block. Numerical agreement on the bounded synthetic step contract does not guarantee identical rank, eligibility, or pruning decisions over a trajectory. This narrows the effect to the integration and policy interaction without isolating a single threshold mechanism. Keep the frozen objective for the dynamic baseline and defer further cache work unless a separately validated selection policy removes the repeated quality regression.

[Audit and decision traces](qualification_evidence/phase261_290/phase267-audit.json)
