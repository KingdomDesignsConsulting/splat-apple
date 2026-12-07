# Phase 256 integrated practical trainer

Integrate the unchanged Phase 230 training step with version-two checkpoints, stable population IDs, seeded splitting, bounded cloning, stable pruning and staged optimizer remapping. This is an opt-in candidate.

The small physical contract exercised 3 explicit clone/split/prune transactions, exact survivor and zero child moments, an exact stored-state round trip, an exact post-restore split and an injected rollback.

The larger trial trained 10,000 points for 17 steps at 256×256. Its 1,922,073-byte checkpoint restored stored state exactly. The next RGB was bitwise exact and the maximum numerical next-step state delta was 2.384e-07.

[Audited evidence](qualification_evidence/phase231_260/phase256_practical_1_audited.json)
