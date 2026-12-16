# Phase 651 · Repeated 1080p qualification and private preview

Resume the Phase 650 reverse-order native gate on the Apple M4. Both signed packages use the same Room and Kitchen scene binaries and calibration. Compare Room B then A, followed by Kitchen A then B, at 1920 × 1080 and 36 submitted slots per second. Each scene's matching camera path and completed motion sample hashes agree with the prior 30 FPS trial. All successfully shown probe frames were unique. Evidence covers scripted presentation and a separate integrated tour.

| Repeat | Shown | Displayed FPS | Slowest 150-slot window |
| --- | ---: | ---: | ---: |
| Room B · viewport-aware | 599/600 | 35.904 | 35.705 |
| Room A · RC2 | 599/600 | 35.930 | 35.668 |
| Kitchen A · RC2 | 599/600 | 35.930 | 35.808 |
| Kitchen B · viewport-aware | 599/600 | 35.941 | 35.709 |

Retain the original Phase 636 zero-worker GPU contention and the Phase 651 first Kitchen A execution as different outcomes. The first Kitchen A worker's window was nearly fully covered. A single attempt to activate only that worker did not uncover it. The 240-second supervisor timeout closed cleanly. The one authorized fresh rerun passed without intervention. Treat this as a recovered display test, not a reliability claim. Reverse-order rollup 8c35503408f9acceca9975fc272a48868b9e7619178771cf0f1a87d5c3847e3b, timed-out run 9b7d940ca10f1f1b6c9119be6e4f19163811ca932507f21e79c8f3e8968a8199, activation record 6e7c1c7334bd261ad6cffe89b8eaaa41552c11d96bd878fd01baf04e40da76d1.

The exact staged package passed the guarded 720p integrated Room and Kitchen tour. Room displayed 119/120 at 29.771 FPS, and Kitchen 120/120 at 29.741 FPS. Both exceed the 15 FPS workload gate. It exercises camera controls and both scene loads through the relocated app. It does not establish interactive input latency or sustained 60 FPS. Tour receipt f68d02f0364299bc4f2124f61e98c23a1d0dc0ff09e40ffd5d8c4aa3e3f0fc76. Shared GPU leases closed after all workloads.

Install a distinct private `Build/0.66-rc3-preview` side-by-side. The app keeps its signed internal 0.66 (605) identity and exact viewport-aware binary `75f45a0f6c4ecf14cca1bf6d1ba0d69370a57d8990f0222c06515b515f82f22f`. Fresh copy, signature, scene verification and packaged navigation all passed before and after atomic addition. All five historical Build inventories passed byte-for-byte readback. Reviewed installation source receipt 1d63473adf74f07337caed9fd48bddcffd5d35fe9bf985c703984c49d541d376, installed readback 518d947dcda3ea443e190f32b5a8cf4d7be51bf6491ae6e134f0944703d8cd4c. Preserve RC2. The viewport-aware renderer can improve 1080p coverage. It contains no scene treatment from Phases 652 onward.

## Phase outcomes

- **651 · PASS · PRIVATE PREVIEW.** Verified 1080p 30 FPS repeat and relocated 720p navigation tour. Added the isolated signed 0.66 RC3 preview and kept all five prior builds.
