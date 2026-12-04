# Phase 194 gradient reference qualification

The independent NumPy float64 oracle uses a scalar per-pixel blend and explicit covariance-factor projection and inversion. It does not call the candidate or reuse its backward formula. The CPU suite passed three tests spanning a closed-form one-pixel derivative, long overlap and early termination, and quaternion sign equivalence with positive projected covariance.

The physical run used two deterministic seeds, arbitrary signed RGB cotangents with a masked element, two finite-difference scales on elementwise projected tests, and an independent directional finite difference. Its projected fixtures cover one pixel, overlapping multi-pixel tiles, empty membership, subthreshold opacity, near-opaque early termination, 330 contributors, and a tight anisotropic footprint. Separate rotated-camera fixtures check all 3D groups and a rejected center's zero derivative.

[Verified gradient evidence](qualification_evidence/phase191_200/audit195.json).
