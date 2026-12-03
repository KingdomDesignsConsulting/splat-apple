# Phase 175 deterministic workload replay

**Qualified for the tested scenarios.** The committed recipe identifies events, seeds, scenes and camera generators. Each verified worker records resolved matrices, intrinsics, dimensions, background, scene replacements, idle events, expected frame checksums, source manifest and dependency identity. The projected budget and parity protocols are explicit in the runner.

The replay includes fixed cameras, registered moving views, mixed resolutions, near-plane and depth ties, dense and offscreen-heavy scenes, empty view, replacement and restoration. 12 identical consecutive camera states reproduced bitwise. The CPU audit independently rebuilds summaries and rejects misaligned camera or frame identities. Checkpoint reuse applies to complete processes. A partial persistent sequence does not establish continuity after restart.
