# Phase 348 corrected training recovery after process death

**Verified on Apple M4.** The four serial workers used authenticated Phase 345 Kitchen inputs, a 640 × 480 preview and the same corrected prepared-trainer source. Starting at step 119, each step-120 checkpoint reproduced the scheduled edit of 53 clones, 75 splits and 128 prunes. The population stayed at 4,096.

| Worker | Child exit | Public outputs |
| --- | ---: | --- |
| Step-120 control | 0 | Exact checkpoint, preview descriptor and completion receipt |
| SIGKILL before receipt link | −9 | Same checkpoint and preview descriptor. Receipt absent |
| SIGKILL after receipt link | −9 | Same checkpoint and preview descriptor. Authenticated receipt present |
| Recovery from the surviving step-120 checkpoint | 0 | Exact uninterrupted step-121 checkpoint and preview |

Both killed children reached their planned link-boundary handshake without emitting a success line. Same-path retries refused both existing directories and preserved their contents. The after-marker receipt matched the control receipt in every field except measured training time. Literal public CPU validation authenticated all 255 training targets and the surviving checkpoint. A mismatched checkpoint hash was rejected before execution. Resuming into a fresh directory reproduced all 19 endpoint tensors, complete checkpoint bytes, preview descriptor and float32 frame hash from the uninterrupted Phase 345 run.

The admission gate recorded 0% GPU utilization for all eight qualifying readings and at least 60% free memory. Maximum child RSS was 98,926,592 bytes. The child exit and file comparisons qualify the publication boundary for process death. Persistence after sudden power loss would require separate evidence.

[Acceptance contract and commands](PHASE348_PUBLICATION_FAULT_CONTRACT.md) · [Independent native readback](phase348_native_publication_fault_readback.json)

To recheck retained private artifacts with the pinned project interpreter:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
python "$d/phase291_320/audit_phase348_publication_faults.py" \
  --report "$p/phase348-publication-faults-20261209-170129.json" \
  --phase345 "$p/phase345-corrected-streams-20261209-165311.json" \
  --out "$p/phase348-audit-$(date +%Y%m%d-%H%M%S).json"
```
