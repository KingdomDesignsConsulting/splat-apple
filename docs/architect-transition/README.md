# Lead architect transition

**Prepared 2026-12-08.** This is the succession package for the next Splat-Apple lead architect, following completion of Phase 290 and the repository consolidation. It is an operating guide and proposed research campaign, not a release qualification or a record of newly executed experiments.

## Start here

| Document | Purpose |
|---|---|
| [01 — Project constitution](01-PROJECT-CONSTITUTION.md) | Permanent objectives, authority, engineering standards, safety and storage |
| [02 — Technical state](02-TECHNICAL-STATE.md) | Frozen baselines, accepted and rejected results, current limitations and primary evidence |
| [03 — Multi-agent operating protocol](03-MULTI-AGENT-PROTOCOL.md) | Capability verification, delegation, concurrency, workspace ownership and independent qualification |
| [04 — Adaptive Phases 291–320](04-ADAPTIVE-ROADMAP-291-320.md) | Next engineering campaign, mandatory gates, alternative tracks and stopping rules |
| [05 — Context continuity](05-CONTEXT-CONTINUITY.md) | Persistent decision records, handoff procedure and future architect succession |
| [Startup prompt](STARTUP-PROMPT.md) | Copyable instructions for the new local lead architect |

## Authority and interpretation

The project owner retains release authority. The lead architect has delegated experimental authority within the approved safeguards; documentation alone does not grant tools, filesystem access, additional usage, permission to publish sensitive data, or authority to merge protected PRs.

Use a local execution session with authorized workspace access if available. Verify actual sub-agent functionality before relying on it; otherwise use the single-agent fallback. Do not spawn workers merely to demonstrate capability. The existing architect conversation may be retained as history, but the project must be recoverable from GitHub and its documented local prerequisites.

The selected experimental trainer remains Phase 260 SH0 at `4012b42e9bd541912d6ee9121d61cfae355e563e`, using the frozen Phase 230 objective and original population policy. Phase 290 adds evidence, not a new recommended trainer. Phase 155 remains the selected experimental forward renderer. Production training, full-resolution reconstruction and application deployment remain unqualified.

## Authoritative documentation

- [Project status](../PROJECT_STATUS.md)
- [Qualification index](../QUALIFICATION_INDEX.md)
- [Branch registry](../BRANCH_REGISTRY.md)
- [Milestone tags](../MILESTONE_TAG_PROPOSAL.md)
- [Local workspace policy](../LOCAL_WORKSPACE.md)
- [Phase 290 engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/80469383977d19bc74df7b78003d5953726f88b9/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/SPLAT_APPLE_PHASE261_290_ADAPTIVE_SCALABLE_TRAINING_ENGINEERING_REPORT.md)

Read the documents in order, then apply the startup prompt. If newer source-bound evidence supersedes this snapshot, reconcile it explicitly before selecting a baseline. Do not infer qualification from a branch name or a successful build.
