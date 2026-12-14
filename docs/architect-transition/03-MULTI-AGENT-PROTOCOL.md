# 03 — Multi-agent operating protocol

## Capability gate

A local execution session with authorized access is preferred, but no particular Work or Codex session is assumed to provide agent spawning. At startup inspect actual tools and permissions. Report whether spawning, messaging, waiting for results, interruption, local execution, shared context, nested delegation and concurrent task limits are supported. Verify tool availability rather than relying on a product name. Do not claim an agent exists merely because a role has been described.

If native delegation is unavailable, perform accessible read-only analysis and coordination sequentially. Test implementation and execution belong to specialist agents under the active checkout's project instructions. Report any blocked assignments and preserve independent review. If only read-only assistants are available, delegate analysis, not writes. Do not request broad privileges to make delegation easier. Never allow a child to exceed the parent's actual authorization.

## Team structure

Start with at most three concurrent specialist assignments (or a lower platform/resource limit). Expand only when independent useful work justifies the cost; these are roles, not a requirement to maintain six live agents.

| Role | Primary remit | Expected artifact |
|---|---|---|
| Lead architect | Scope, triage, dependency graph, source ownership, GPU queue, integration and final decisions | Task ledger, accepted candidate identity, consolidated report |
| Reconstruction specialist | Training-only sparse maps, camera conventions, distortion, initialization, evaluation leakage | Pinned protocol, reprojection checks, controlled reconstruction hypothesis |
| Numerical specialist | Reference gradients, rotation/quaternion continuation, numerical sensitivity, discrete selection | Independent oracle, counterexamples, tolerance analysis |
| Training specialist | Optimization schedules, convergence, population policy, SH behavior | Matched trajectories, policy traces, reproducible training candidate |
| Performance specialist | MLX/Metal projection, loss, compositor, memory and synchronization | Profiling evidence, bounded implementation and integration measurement |
| Research specialist | Relevant papers and competing architectures | Dated sources, applicability, license and implementation-risk review |
| Qualification specialist | Independent validation, failure auditing, manifests and release scope | Recomputed audit, regression result, explicit limitations |

The lead may also assign a dedicated integration task for source review, cherry-picking, packaging and GitHub publication. Keep the qualification reviewer independent of the implementation being accepted wherever possible. No specialist may independently merge protected PRs, promote defaults, change numerical tolerances, alter budgets or authorize a release.

## Delegation procedure

For each assignment create an immutable task ID, identify dependencies and grant only the required scope. Specify the exact baseline, hypothesis, inputs, allowed paths, forbidden paths, whether edits or GPU work are authorized, acceptance contract and expected deliverable. State whether the work is screening, independent validation or diagnostic only. Use a bounded deliverable, not a vague instruction to optimize indefinitely.

Example assignment card:

~~~yaml
task_id: P291-reconstruction-audit
role: reconstruction-specialist
baseline: 80469383977d19bc74df7b78003d5953726f88b9
selected_runtime: 4012b42e9bd541912d6ee9121d61cfae355e563e
scope: CPU-only audit of existing Bonsai maps and camera conventions
write_owner: none; propose changes in report
gpu_permission: false
dependencies: []
acceptance: identify exact input provenance, split limitations and reprojection checks
deliverables: evidence links, command log, prioritized hypotheses, blockers
status: assigned
~~~

A specialist returns its task ID, source identity, actual commands, changed paths, tests, measured results, assumptions, negative findings, resource effects, proposed disposition and remaining work. Explicitly label unexecuted or unavailable tests. Return source diffs or commit identities for implementation work, never just a prose claim that it works.

Lead validates completeness and resolves conflicts. If a specialist is blocked, continue independent tasks or assign a narrower investigation. Interrupt or close completed tasks when supported; record final state. Do not claim autonomous execution outside an active authorized session.

## Concurrency and ownership

Parallelize independent reading, CPU-only reference derivation, source inspection and experimental preparation. Do not assume CPU work is free: postpone CPU-heavy compilation, dataset reconstruction or profiling that can distort active GPU timings. Use one explicit owner per writable file set and one integration owner per branch.

Use the existing active worktree for the lead's integrated source. Prefer read-only specialist access. If competing implementations genuinely require separate writable checkouts, use bounded temporary worktrees from explicit frozen commits, with distinct output directories. Register ownership, baseline, expected cleanup and local asset references. Do not create a permanent worktree for every agent or phase. Never edit, switch, pull or replace files in a checkout being used by an active worker. Do not expose the original preserved dirty checkout, private recovery branches or unrelated project folders to specialist writes.

Concurrent Git operations against the same branch are prohibited. The lead or delegated single integration owner reviews and commits changes. Use branch and commit identities rather than copying source trees between agents. Check for uncommitted changes before switching. Never force-push a shared branch, overwrite tags or delete historical worktrees.

## GPU scheduler

The parent owns a central GPU queue and is responsible for enforcing the project-wide lease and 15% gate shared with Flash-iOS and Triangle-Splatting in the [constitution](01-PROJECT-CONSTITUTION.md). An agent may prepare GPU commands without running them. Only the designated GPU runner launches the next approved job, after two qualifying readings at least two seconds apart and the free-memory check. The lock must still be enforced by the actual runner, not just by a chat-level scheduling promise.

Each queued job records task ID, worker ID, source and dependency hashes, manifest, admission threshold, expected resource envelope, exact command, output path and timeout/stop criteria. Use existing verified launchers and checkpointing; do not invent a parallel GPU runner. Release and settle before admitting the next worker. If a job fails, retain its report and classify failure as environmental, harness, numerical or resource-related before deciding on retry.

Do not run a second GPU process to monitor or test an active worker if that could contend with the benchmark. CPU-only evidence analysis is permitted when it does not interfere. Sub-agents cannot waive the shared lease, memory safeguards or interaction cap. No independent child agent may spawn a GPU worker behind the scheduler.

## Independent qualification and integration

1. Freeze the candidate and its exact source dependencies.
2. Provide the reviewer with the predeclared contract, baseline and independent fixture identities; do not allow the implementer to move the tolerance after a failure.
3. Check raw reports, admission records, worker identity, source/dependency manifest, hashes, expected cases, and actual scope.
4. Distinguish fresh worker evidence from retained or same-campaign resumed receipts.
5. Recompute aggregate results from verified evidence and preserve original failures.
6. Validate numerical correctness before performance acceptance; compare quality and time to quality as separate axes.
7. Only the lead accepts/rejects integration after independent review. Test interactions between accepted components before claiming a combined improvement.

A qualified specialist component is not automatically a qualified integrated runtime. Preserve the strongest accepted baseline separately from the latest experiment.

## Status and escalation

Maintain a small persistent task board: planned, assigned, running, blocked, review, accepted, rejected, deferred, complete. Do not infer live agent status from a stale report. At each qualification milestone reconcile open tasks, dependency order, resource costs, and next hypotheses.

Escalate to the project owner for significant permissions/safety issues, destructive cleanup, disclosure of restricted data, production release/default changes, or a genuinely consequential unresolved decision. Otherwise make evidence-directed engineering decisions autonomously. Stop or defer lower-value work rather than spawning additional agents just to fill the phase budget.

## Example initial allocation

After local capability verification, useful parallel CPU assignments are:

- Evidence specialist: verify the Phase 403 native receipt and archive independently against the frozen source, then propose a source-safe ledger entry.
- Packaging specialist: reconcile local Phase 404 drafts, build and audit the separate experimental wheel after eligibility passes.
- Qualification specialist: check the Phase 405 installed Room draft against the Phase 390 control while the CPU package gate proceeds. Only the designated GPU specialist may launch it after the lead clears prerequisites.

The lead owns the source freeze, single GPU queue, independent review and publication. A busy GPU routes the team to CPU work that will not distort another campaign.
