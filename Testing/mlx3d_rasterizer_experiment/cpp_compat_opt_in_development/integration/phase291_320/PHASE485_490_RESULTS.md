# Phases 485–490 · Guarded preview integration and open GPU gates

Host Apple M4, 24 GB, macOS 26.7.3, arm64. [Viewer guide and exact commands](../../../../../Native/SplatApple/README.md) · [Initial verification](PHASE476_484_RESULTS.md). The native integration is private and opt-in. No qualification of a new renderer, training path, performance improvement, other device, notarized distribution or production default.

## Evidence

All digests below are SHA-256. Keep raw data, full receipts, apps, wheels, logs and paths private.

- Candidate e7e25d14 omitted the worker seed. Review and a CPU mock caught this before any GPU launch. Corrected source 7ae2d643bbc0ed3848172ba5b2b96787667d9bc9 binds the original seeds. Bridge f0b0a3f0008348dc54b3a33bac69b96e4c1a01188007b7780d3e17643b000d7e. Mock receipt 718b229959c3dd1d38641c07ae172c67f3413c0e50fb1a4f7f7a3c1d5b9776e8.
- Local ad hoc signed binary 96fd70e529d8c6c4419c3c636552a0b0a208dd45ee4b3a7cd67af4546268edc8. Independent review confirmed the signature, library and 102 preflight sources. The two CPU preflight reports were 1eb29d91c093dfa053e86f444bf079dfe4815016ac15c6e6f9407a41cf3a7775 (Room, 38001, train-0138) and ba0bdb34f655eb4dad712c72bd90ccac5c5e49a837191c896374a57804f4ff04 (Kitchen, 20402, train-0090).
- Room first attempt INCOMPLETE. Twelve readings between 20% and 41% exceeded the 15% limit. Supervisor 9d42576df3e408feb7d5da9f95395bae50e0c7870b07f424a0440148e651e76b and response 63cf38eeb85f8ea2011c2bdc83fa2f781f2774fd4d13c21f2e28699936e5e578. Confirmed owner closure, zero workers, no replacement frame. The log records failure without a numeric exit code.
- Recovery audit 67f3d388e628047bbc1ab8abff777116adaf7ad39ba9fd9452cbfdbd52e0fe12. Missing, oversized, named pipe and malformed copies of each input type failed. The original files were unchanged.
- Offline audit 6d3219e69bfde06629259af4ee044fd54c87bdf14bd02224e9c922413761b133. A relocated signed copy verified all eight frames from an empty working directory with an empty search path directory. All 27 linked dependencies were system libraries. This covers headless verification only.
- A five-minute passive follow-up sampled GPU utilization 60 times. Only one reading met the threshold. No retry launched. Log 2e09665865970dfcd825d964a7ec898281f1fb9ff37f7e9d88399f5813a12b58. Activity Monitor visibility restored and common lease unheld.

## Next decision

Resume Phase 486 Room, then Phase 487 Kitchen, using the guarded native command when GPU admission permits. Finish the Phase 490 review before Phase 461. Keep 461–475 next, 491–500+ after that and 451–460 last. Announce each phase when it starts. Use the approved binary and matching preflight manifests with fresh output paths. Require two readings at or below 15% at least two seconds apart, thermal and memory admission, inherited lease, existing resource limits, one fresh worker, exact float and PNG identities, decoded RGB, AppKit raster comparison and owner closure. Preserve the failed receipt and all historical evidence.

## Decisions

- 485 · PASS. Pinned native bridge passed both CPU preflights and mock failure checks.
- 486 · INCOMPLETE. Room GPU admission busy. No worker ran.
- 487 · INCOMPLETE. Kitchen CPU checks passed. Fresh render queued behind Room.
- 488 · PASS. Verified busy failure, evidence preservation and rejection of 12 invalid libraries.
- 489 · PASS. Relocated viewer verified eight frames offline.
- 490 · INCOMPLETE. Review recorded. Both live render checks remain open.
