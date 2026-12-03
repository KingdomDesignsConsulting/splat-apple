# Splat-Apple Phases 164–170 engineering report

Retain Phase 155 as an opt-in on the tested Mac mini M4. The sustained dense QHD regression remains a release limitation. Phase 164 isolated a predecessor-sensitive result, and Phase 165 preserves rank8 as a rejected research experiment. The initial campaign now has two captured-scene benchmarks, a bounded sustained session, a progressive scale envelope, and a separate local forward package disposition.

| Phase | Evidence and decision |
|---|---|
| 164 | [Dense highres regression](PHASE164_DENSE_HIGHRES_REGRESSION.md) |
| 165 | [Rank8 eligibility decision](PHASE165_RANK8_ELIGIBILITY_DECISION.md) |
| 166 | [Real scene benchmarks](PHASE166_REAL_SCENE_BENCHMARKS.md) |
| 167 | [Sustained rendering and thermal stability](PHASE167_SUSTAINED_RENDERING_AND_THERMAL_STABILITY.md) |
| 168 | [Large scene scalability](PHASE168_LARGE_SCENE_SCALABILITY.md) |
| 169 | [Packaging installation and portability](PHASE169_PACKAGING_INSTALLATION_AND_PORTABILITY.md) |
| 170 | [Final forward renderer release decision](PHASE170_FINAL_FORWARD_RENDERER_RELEASE_DECISION.md) |

- 36 new GPU workers, 232 paired RGB checks, and 0 reused campaign checkpoints. Maximum admitted GPU 30%, minimum admitted free memory 57%.
- Reconstructed workloads: Bonsai (206,613 Gaussians) and Fern (10,091), sampled from registered cameras at 360p, 720p, Full HD and QHD. The camera and asset manifest carries identities without scene binaries.
- Sustained real rendering: 2,483 synchronized frames over 180.09 seconds. Scoped operating envelope and thermal sampling details are in Phases 167–168.
- Local artifact: Qualified for local forward-only installation on the tested M4. Source identity and exact dependency fingerprints are in the Phase 170 audit. Retained 65 contracts, five native boundaries and 396 sorting fixtures are reported separately from fresh tests.

[Experimental campaign branch](https://github.com/KingdomDesignsConsulting/splat-apple/tree/experiment/m4-phase164-dense-fallback) · [Frozen Phase 155 baseline](https://github.com/KingdomDesignsConsulting/splat-apple/commit/c9e7c1aaa024260b423a4203ffbaf91d90d3294d) · [Original release](https://github.com/KingdomDesignsConsulting/splat-apple/commit/006330276a6e6737cea22f7bdd2ce5e21c2286e8) · [Reproduction instructions](RENDERER_QUALIFICATION_GUIDE.md)

GitHub is the evidence archive. Drive remains blocked by the prior review.
