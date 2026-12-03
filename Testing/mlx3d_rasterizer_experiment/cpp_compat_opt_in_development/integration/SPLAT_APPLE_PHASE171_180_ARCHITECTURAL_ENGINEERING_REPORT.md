# Splat-Apple Phases 171–180 architectural engineering report

Retain Phase 155 for documented opt-in rendering on the tested M4. The separate exact telemetry wrapper and guarded replay add observability and explicit workload limits. Dense QHD remains unresolved. The near-plane shortcut, approximate LOD and host hierarchy are retained as research and are excluded from the recommended runtime.

| Phase | Result |
|---|---|
| 171 | [Workload and allocator instrumentation](PHASE171_WORKLOAD_AND_ALLOCATOR_INSTRUMENTATION.md) |
| 172 | [Dense qhd resource history](PHASE172_DENSE_QHD_RESOURCE_HISTORY.md) |
| 173 | [Scene duplicate and memory budget model](PHASE173_SCENE_DUPLICATE_AND_MEMORY_BUDGET_MODEL.md) |
| 174 | [Runtime telemetry and resource safeguards](PHASE174_RUNTIME_TELEMETRY_AND_RESOURCE_SAFEGUARDS.md) |
| 175 | [Deterministic workload replay](PHASE175_DETERMINISTIC_WORKLOAD_REPLAY.md) |
| 176 | [Conservative spatial culling analysis](PHASE176_CONSERVATIVE_SPATIAL_CULLING_ANALYSIS.md) |
| 177 | [Exact view culling qualification](PHASE177_EXACT_VIEW_CULLING_QUALIFICATION.md) |
| 178 | [View dependent lod decision](PHASE178_VIEW_DEPENDENT_LOD_DECISION.md) |
| 179 | [Hierarchical scene processing](PHASE179_HIERARCHICAL_SCENE_PROCESSING.md) |
| 180 | [Architectural integration and qualification](PHASE180_ARCHITECTURAL_INTEGRATION_AND_QUALIFICATION.md) |

Fresh qualification included 25 GPU workers, 65 API contracts and 172 protected RGB comparisons. The replay and archive reference Bonsai and Fern by exact file and camera manifests. The package, legacy, source and dependency proof use retained source-identical evidence where appropriate. The disposable qualification dependency digest is `c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa`. Phase 155 and protected Fast SHA-256 values are in the retained audit. PR #1 remains draft and unmerged.

[Experimental branch](https://github.com/KingdomDesignsConsulting/splat-apple/tree/experiment/m4-phase171-workload-budgeting) · [Frozen Phase 155](https://github.com/KingdomDesignsConsulting/splat-apple/commit/c9e7c1aaa024260b423a4203ffbaf91d90d3294d) · [Checksummed evidence](qualification_evidence/phase171_180/) · [Reproduction](RENDERER_QUALIFICATION_GUIDE.md)

Scene binaries remain local. GitHub holds the new evidence. Drive archival remains blocked under its previous review.
