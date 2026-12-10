# Installed streamed training and corrected preview on Apple M4

The private 0.2.0.dev344 wheel reproduced the Phase 342 streamed training checkpoint and the Phase 340 corrected spill preview on Apple M4. The two serialized processes used the installed package from an empty working directory on CPython 3.13, macOS 26 arm64. Their origin receipts verified 21 and 15 imported project modules, respectively, against the published source inventory.

| Installed command | Native result | Process wall time | Peak process RSS |
| --- | --- | ---: | ---: |
| Streamed Kitchen training, 640 × 480 | Resumed at step 119, reproduced the step-120 population edit, and wrote the same step-121 checkpoint bytes as uninterrupted training. Loss 0.2028965950, 861,009 train-preview interactions. | 2.425 s | 97,648,640 bytes |
| Corrected two-Gaussian preview, 32 × 16 | Matched the Phase 340 float32 frame, PNG bytes and decoded RGB. The saturated-key renderer retained both interactions. | 1.371 s | 61,997,056 bytes |

The frozen wheel SHA-256 is `ca25d175dea82271dc15463ed3a71bcba5a4b6c9072bd9f41fd950c08161b18c`. Two builds agreed. The isolated install passed all 40 CPU tests, including legacy CLI coverage. The source inventory binds to GitHub commit `8d0cc5c848ab1804cb5ab70a480f3a73877132d5`.

The first physical attempt ended before worker admission when the shared supervisor detected an active experiment PID. Its retained report SHA-256 is `ac406e1834ecf9e64bcda04849851502ee0507cde18d653dc525566438bc7132`. After the PID exited, a fresh attempt executed both workers. The four admission readings were 0%, 6%, 7% and 6%. The passing report SHA-256 is `3240a6d5e3e51b43be25abfb529ae76e7b6fed1d4de7d20a69cfcf563f37b431`.

This qualification covers deterministic SH0 streamed continuation and the separate corrected preview backend. Corrected training, additional chip architectures, distribution to end users and reconstruction quality each require separate evidence. No development or final images were used.
