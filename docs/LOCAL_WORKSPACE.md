# Local workspace policy

Keep the default checkout clean. Maintain separate checkouts for the Phase 155 forward reference, the Phase 260 evidence reference, and the active campaign. Use the exact [qualification references](MILESTONE_TAG_PROPOSAL.md) to recreate historical source. Phase 260's runtime and evidence references have distinct scopes.

Share local scenes between checkouts. Use explicit asset-root configuration and portable launchers. Store private checkpoints, model binaries and wheels outside source checkouts with recovery instructions. Keep temporary output and rebuildable dependency caches separate from historical archives.

Classify each generated item when it is created.

| Class | Retention |
|---|---|
| Permanent evidence | Publish approved source, reports, audits, checksums, manifests and reproduction instructions on GitHub. |
| Reproduction prerequisite | Record the exact identity, dependency hashes, source commit and access requirements. Preserve unique inputs. |
| Recoverable private artifact | Keep access-controlled independent backups. Verify the recovery path before removing a working copy. |
| Temporary diagnostic output | Record its purpose and review it after extracting durable evidence. |
| Rebuildable dependency | Reuse verified package downloads. Rebuild isolated environments from recorded pins and compiler details. |
| Disposable cache | Remove after the consuming processes exit and applicable audit and recovery checks pass. |

Preserve unique uncommitted source and evidence before retiring a checkout. Verify the backup and known path dependencies. Use Git to remove an approved registered worktree after confirming that its source can be checked out at the exact commit.
