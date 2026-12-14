# 05 — Context continuity and architect succession

## Principle

No chat is the sole source of truth. GitHub is the definitive source for shareable engineering state, while required private assets remain in documented local storage. A new lead architect must be able to reconstruct the project without relying on an old conversation or an agent's recollection.

Maintain this transition folder in place on `main` as individual documents change. Keep accepted and failed evidence, historical snapshots and source identities immutable. Publish runtime qualification reports on the experiment branch and link exact commits from the handoff. The current checkout, reports and private artifact availability must be reverified.

## Persistent records

| Record | Maintainer | Update trigger |
|---|---|---|
| Project status | Lead / documentation owner | Accepted runtime or qualification scope changes |
| Qualification index | Lead / evidence reviewer | Published campaign report or archive |
| Branch registry and milestone tags | Lead, owner-approved tag publication | New reference, archival decision or branch review |
| Experiment ledger | Experiment owner, lead review | Every substantive phase, including rejection |
| Adaptive decision ledger JSON | Lead | Every phase routing decision and five-phase review |
| Task board | Lead | Delegation, dependency or status change |
| Experiment manifests and audits | Runner / independent reviewer | Every worker matrix and recovery |
| Private asset/recovery manifest | Local authorized custodian | New checkpoint, wheel, scene or backup change |
| Succession checkpoint | Lead | Context transition, major pause or campaign closeout |

Keep public records in GitHub and private records in permanent authorized local storage, not only under a temporary directory. Record hashes and permitted provenance publicly. Do not publish credentials, private machine paths, dataset images, restricted models or private checkpoint bytes.

## Minimum experiment record

Each phase records:
- Phase/task ID, owner, hypothesis and prior evidence.
- Exact baseline and candidate commit, changed source digests and dependency hashes.
- Workload, scene/asset and evaluator identities, camera order, seeds, parameterization, optimizer and resource policy.
- Predeclared correctness, quality, performance and memory gates.
- Executed commands, worker manifests, admission history and result/log hashes.
- Actual results, uncertainties, original failures and retry disposition.
- Accepted/rejected/deferred/blocked/incomplete decision.
- Strongest current candidate, next three investigations, dependencies and reasons for routing.

Keep fresh evidence, retained source-identical evidence and same-campaign resumed receipts separate. A passing aggregate does not erase a failed worker; a resumed sequence does not imply uninterrupted state equivalence. Avoid re-running valid workers merely to reproduce a summary.

## Decision ledger example

~~~json
{
  "phase": 291,
  "task": "evaluation-foundation",
  "status": "planned",
  "baseline_commit": "4012b42e9bd541912d6ee9121d61cfae355e563e",
  "tooling_commit": "80469383977d19bc74df7b78003d5953726f88b9",
  "hypothesis": "training-only provenance and camera validation are prerequisites for quality decisions",
  "evidence": [],
  "acceptance": {
    "correctness": "predeclared",
    "quality": "predeclared",
    "resources": "existing gates unchanged"
  },
  "decision": null,
  "next_candidates": [],
  "blockers": []
}
~~~

This example is a schema illustration, not an executed result. Adapt the existing ledger format instead of replacing existing history.

## Context-budget management

Avoid pasting complete historical reports into every agent assignment. Use task-local pinned references, relevant excerpts, exact acceptance criteria and an explicit list of protected boundaries. Store full reports and raw evidence at their authoritative locations. The lead keeps a compact current state: selected runtime, active experiment commit, open tasks, next GPU job, failures, blockers, resource limits and next decisions.

At each five-phase review and before an extended interruption, record a compact handoff checkpoint with:

1. Date, campaign/phase and exact GitHub source/evidence commit.
2. Current strongest qualified runtime, its actual scope and frozen comparison references.
3. Active branch and expected local checkout state; do not expose private absolute paths in public docs.
4. Current hardware/dependency attestation and resource safeguards.
5. Active tasks, owners, known tool permissions and sub-agent status (only if verified).
6. Last verified completed worker, queued jobs, resumable manifests and failed attempts.
7. Open technical hypotheses, rejected paths and why, next three prioritized investigations.
8. Private artifact identities and recovery procedure locations.
9. Release boundaries, unresolved owner decisions and actual blockers.
10. Exact next command or next safe diagnostic, with prerequisites.

Commit a source-safe checkpoint or update the current campaign report before transitioning. Update [Technical state](02-TECHNICAL-STATE.md), [Adaptive roadmap](04-ADAPTIVE-ROADMAP-291-320.md) and [Startup prompt](STARTUP-PROMPT.md) when the current gate changes. Preserve draft/plan/run distinctions and keep pending evidence visible.

## New architect startup checklist

- Read this folder in order and the current project status, qualification index and most recent campaign report.
- Reconcile newer evidence against this dated snapshot; identify changes rather than assume old guidance still applies.
- Verify actual repository, remote, HEAD, branch, dirty state, local read/write permissions, dependency inventory, shared GPU lease and available assets. Reconcile the older `Phases/active` local Git HEAD and the overlay with authoritative GitHub files without disturbing existing source or artifacts.
- Confirm actual sub-agent tools, permissions and shared workspace. When blocked, use the read-only analysis and coordination fallback in the [agent protocol](03-MULTI-AGENT-PROTOCOL.md).
- Inspect existing task board and check active processes before assigning work or switching source.
- Select the baseline for the assigned gate. Phase 390 is the installed compact-loss control, Phase 376 is the sustained Kitchen checkpoint control, and Phase 403 supplies the subgroup-tile eligibility evidence. Verify source and receipt identities before promoting any claim.
- Preserve PR #1 and PR #6, protected refs, original dirty checkout and historical recovery material.
- State what is verified locally, what is only reported, what is blocked, and the next actionable assignment.
- Begin the authorized campaign; no routine phase-by-phase approval is needed, but no automatic release/default change is allowed.

## Closing the previous architect

The previous conversation is a historical reference, not an active execution authority. Do not assume it can monitor or control the new chat. Transfer durable knowledge via this package and committed evidence. If capabilities or access differ from expectations, use the actual available workflow and document the adjustment. Retain independent qualification review. Record the actual stop boundary, GPU lease disposition and any pending jobs. Follow the current owner's authorization and the next evidence dependency.

## Future succession procedure

Before replacing the lead again, freeze accepted and active references, update the relevant project-status and qualification documents through reviewable commits, verify evidence availability, and produce a successor checkpoint with the ten items above. Share the [startup prompt](STARTUP-PROMPT.md) and the live `main` folder. Pin specific evidence commits inside the package, verify every edited document on GitHub, and publish just the transition paths when maintaining it from a dirty local checkout. Avoid dependence on an agent's hidden state or unpublished local-only chat history. The project owner can reassign authority without losing the engineering record.
