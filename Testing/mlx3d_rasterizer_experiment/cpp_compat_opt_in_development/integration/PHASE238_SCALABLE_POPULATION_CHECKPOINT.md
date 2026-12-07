# Phase 238 scalable population checkpoint prototype

The Phase 230 checkpoint format remains frozen with its 8,192-row restore cap. The experimental version-two format uses a fixed SH0 tensor layout and an independent 100,000-row storage bound. At the bound, the payload is 19,200,000 bytes before the header. The format stores parameters, first and second moments, stable IDs, parent IDs, gradient scores and observation counts. Its header binds the fixture identity, optimizer protocol, iteration, sampler order, population policy, PCG64 state and SHA-256 hashes for each tensor. The header has a separate SHA-256.

The reader checks the exact total size and field layout before loading tensor bytes. It rejects invalid lineage, nonfinite values, negative second moments, truncated or trailing data and digest changes. The writer validates tensors and uses atomic, exclusive publication. Version-one states remain readable through their existing API. Version two accepts only its own format. No automatic conversion is implemented.

CPU acceptance covers an exact 50,000-row data round trip, overwrite rejection and bit mutations. The actual MLX population object additionally passed exact continuation of a seeded split and a late failure that left its checkpoint bytes identical. This establishes storage and CPU transaction behavior. The gated runner contains separate GPU checks for 10,000-row training and reload, real-scene growth and sustained resume.

[Checkpoint source](../../../../mlx_gs/training/practical_checkpoint.py) · [Checkpoint tests](test_practical_checkpoint.py) · [CPU transaction tests](test_practical_population_cpu.py)
