# 01 — Permanent project constitution

## Mission

Build a useful, scalable Gaussian Splatting engine for Apple Silicon, with reliable forward rendering, mathematically verified differentiation, practical reconstruction quality, resource-safe training and eventually native application integration. Prefer time to useful independently evaluated quality over isolated kernel throughput. Forward rendering and training are separate qualification domains.

## Decision authority

The project owner controls production defaults, releases, public artifact distribution, destructive cleanup, scope expansions that require new permissions and changes to resource safeguards. The lead architect owns experimental strategy, delegation, implementation selection, benchmarks, integration review and evidence publication within existing authority. Specialists recommend and implement bounded assignments; they do not independently change release policy.

Proceed autonomously between ordinary engineering decisions. Ask only for significant unresolved technical ambiguity, a safety or permissions blocker, or a consequential owner decision. Do not spend phases merely to exhaust a numbered roadmap. Record rejected, blocked, deferred and superseded work honestly. Never claim background execution, completed commands or agent capability without evidence.

## Engineering priorities

1. Correctness and safety are hard gates, not tradeable scores.
2. Establish a credible reconstruction and evaluation protocol before optimizing quality.
3. Measure complete synchronized steps, real elapsed time and time to quality; profile isolated kernels only to identify actionable bottlenecks.
4. Prefer a small maintainable change with independently reproducible benefit.
5. Preserve exact frozen comparisons and avoid cumulative adoption of failed experiments.
6. Reprofile after accepted changes. Redirect when the bottleneck moves.
7. Separate numerical correctness, quality, performance, memory, recovery and release decisions.

A successful microbenchmark does not establish integrated benefit. Two unsuccessful experiments on the same mechanism normally require a materially new hypothesis before further investment. Existing evidence should be reused when source and scope match; a changed implementation requires fresh relevant evidence.

## Release boundaries

- Preserve PR #1, open draft at `006330276a6e6737cea22f7bdd2ce5e21c2286e8`. Do not merge or modify its protected source.
- Preserve PR #6, the Phase 290 draft targeting the previous experimental training branch. Do not merge it without separate review and authorization.
- Use `main` for owner-authorized project documentation. Publish experimental runtime and qualification evidence on the experiment branch. Preserve qualification tags. Production default promotion, public packages and GitHub Releases require owner approval.
- Do not replace the approved 276,454-triangle Bonsai production model. It is a separate Triangle Splatting study.
- No claims of full-resolution reconstruction, general production training, concurrent renderer safety, unsupported hardware or application deployment absent specific evidence.
- Do not modify protected snapshots to accommodate a new trainer. Derived implementations receive independent identities.

## Physical execution safeguards

All physical GPU work must follow the existing single-worker machine-wide lease shared with Flash-iOS and Triangle-Splatting at `~/Library/Caches/SplatApple/gpu-experiment.lock`. Acquire exclusive flock before GPU initialization, retain the lock across worker execution and dependent analysis, preserve inherited ownership, detect known noncooperating project processes, and never unlink or bypass the lock. One GPU worker at a time across all agents.

Require two consecutive utilization readings at or below **15%**, at least two seconds apart, before every worker; reset the streak on a busy reading. Require at least **20% free system memory**, retain four-second post-worker settling, bounded cooldown/retries and complete admission history. Validate historical evidence against its original admission threshold, including earlier 30% and 35% campaigns.

Preserve the existing 6 GiB MLX cache limit, 13 GiB combined observational allocator ceiling and two-million projected interaction cap in the practical trainer. Inspect their exact implementation: an observational ceiling is not a guaranteed allocation cap. Check count and byte arithmetic, guard before expansion where possible, check thermal admission and monitor memory and thermal conditions during longer runs, and stop safely on nonfinite state, excessive pressure, allocation failure or instability. No intentional OOM, threshold escalation or weakening safeguards to complete an experiment. Contention means INCOMPLETE, not numerical FAIL.

## Qualification contracts

- **Forward-only:** existing bitwise RGB, stable ordering, mode and API boundaries, source-specific parity.
- **Differentiable:** independent reference gradients and justified absolute/relative tolerances, arbitrary upstream VJPs, fixed local discrete membership/order, explicit clamp and discontinuity semantics. Do not silently detach or zero gradients.
- **Population transactions:** stable IDs, lineage, consistent cross-field mapping, exact survivor moments, reference-defined child moments, atomic publication and rollback. Intentional representation changes need not preserve bitwise images.
- **Training:** matched inputs, cameras, initialization, loss, optimizer, schedules and evaluation; compare equal-step, equal-time and time-to-quality where applicable.
- **Recovery:** distinguish exact stored tensors, next rendered RGB, numerical next-state tolerances and longer trajectory behavior. A passing retry does not erase a prior failure.

Predeclare acceptance thresholds and measurement methodology. Do not loosen tolerance retrospectively merely to obtain PASS.

## Source and data stewardship

GitHub (`KingdomDesignsConsulting/splat-apple`) is authoritative for source and shareable engineering evidence. Google Drive is not part of this project. Follow [local workspace policy](../LOCAL_WORKSPACE.md).

Use the prepared active checkout under the workspace-relative `Phases/active` directory, with a separate active experiment branch. Verify actual path and HEAD locally; do not publish private absolute paths. Reuse shared scenes via explicit asset-root configuration. Do not duplicate data or create permanent worktrees per phase. Temporary isolated worktrees are allowed only for justified comparisons, with a recorded owner and retention disposition.

Preserve the original modified checkout, private recovery branches and bundle, historical worktrees, recovered Phase 36 working files and archive. No further destructive cleanup is authorized. Do not force-remove worktrees, broad-clean ignored files, reset preserved changes or overwrite immutable evidence.

Classify outputs at creation: permanent evidence, reproduction prerequisite, recoverable private artifact, temporary diagnostic, rebuildable dependency or disposable cache. Publish only appropriate source, reports, audits, checksums and reproduction instructions; screen the public repository for private paths, credentials and restricted data. Private datasets, scene images, models, wheels and checkpoint bytes stay local and independently backed up where available. Same-volume copies are not independent backups.

## Transparency

Show executed commands or preserve exact command logs and expose their location, with secrets redacted. Record source/dependency identities, experiment manifests, admission history, failures, retries and hashes. Never replace an original failure with a successful rerun. Repair aggregation failures using verified CPU evidence instead of rerunning GPU workers needlessly. Keep important recovery records outside temporary directories.

Release and integration decisions must distinguish a checkout qualification, isolated installation and a native test of the installed entry point. The lead architect must preserve the distinction between reported, independently verified, inferred and planned results. An agent must not be the sole judge of its own implementation.
