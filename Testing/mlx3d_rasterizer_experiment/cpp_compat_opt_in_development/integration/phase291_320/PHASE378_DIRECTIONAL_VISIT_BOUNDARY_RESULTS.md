# Phase 378 directional replay visit limit

The literal streamed training CLI refused the synthetic case with 1,415 planned tile interactions and 2,002,225 directional replay visits. It exited with status 1, emitted the expected visit-budget error on stderr, wrote no stdout, left the output absent, and preserved the fixture bytes.

> Streamed prepared training failed: Directional mean replay needs 2,002,225 tile visits, above the 2,000,000 budget

The CPU check admitted the 1,414-row worklist at 1,999,396 visits. The production pullback checks the worklist before creating or invoking a directional factor or replay kernel. The experiment exercised one guarded native CLI child and read zero training source photos.

The clean M4 campaign read 0% and 0% GPU utilization against the 15% shared admission threshold. The lease was released at 18:09:17 PST on December 9, 2026. The CPU readback verified 47 frozen sources, the supervisor and worker records, and the literal stdout and stderr bytes. The report SHA-256 is `a882d36f39b860abde8f3ca30bbf134ea309cf63110f9dd8347ac5baece51228`.

- [Frozen source](https://github.com/KingdomDesignsConsulting/splat-apple/tree/693f7a770688ade06738e239df35231ad3160869)
- [Experiment contract](PHASE378_DIRECTIONAL_VISIT_BOUNDARY_CONTRACT.md)
- [CPU preflight](phase378_directional_visit_cpu_readback.json)
- [Native evidence readback](phase378_directional_visit_native_readback.json)
