# Phase 369 experimental directional backend restart results

The version-4 backend passed five serialized M4 workers on the frozen two-view Kitchen fixture. The dedicated first-update probe observed one selected row, one directional interaction and 310 tile visits on train-0049. The returned direct mean-gradient bytes matched the mean gradient applied to row 713. The chosen gradient differed from the corrected-v3 control. The selected mean parameter moved, and the published step-1 checkpoint preserved that parameter and its Adam first moment. Forward pixels, loss, the unselected mean-gradient rows and the four other gradient fields matched the independently initialized corrected-v3 control bit for bit. A separate fresh control on train-0000 observed zero eligible rows and zero directional worklist calls, with exact forward, loss and all five gradients.

The four subsequent literal CLI processes reproduced the full alternating exposure. The step-120 event cloned 78 points, split 50 and pruned 128. The live population remained 4,096 and the next ID advanced to 4,274. Step 121 matched across the uninterrupted and resumed checkpoints, including their optimizer and RNG state, all 19 tensors, complete bytes, loss and corrected float32 preview hash. The external train-0049 preview reproduced that frame hash with 635,379 tile interactions. Its 640 × 480 PNG and decoded RGB matched their recorded digests.

| Literal CLI process | End-to-end wall time | Peak process RSS |
| --- | ---: | ---: |
| Uninterrupted training to step 121 | 9.600 s | 168.09 MiB |
| Prefix training to step 119 | 9.456 s | 170.53 MiB |
| Resume from step 119 through 121 | 0.390 s | 87.34 MiB |
| External corrected preview | 0.270 s | 71.30 MiB |

All ten launch admission readings were 0% under the shared 15% ceiling, and minimum sampled free memory at admission was 60%. The instrumented worker's peak observed MLX allocation was 383,848,762 bytes. Those figures measure separate resource boundaries. The final checkpoint SHA begins with eebbe214, and the native report SHA begins with 728a046c.

The two cameras and target rows came from the previously authenticated training store. The physical run opened no raw photos or held-out imagery. The source corrected-v3 checkpoint was rejected on the new backend, and the new step-1 checkpoint was rejected by the corrected-v3 loader. This result qualifies experimental activation and recovery on the measured fixture. Throughput comparison, package qualification and reconstruction quality each have their own evidence gate.

[Native readback](phase369_directional_restart_readback.json) · [Prepared fixture](phase369_directional_fixture_readback.json) · [Frozen contract](PHASE369_DIRECTIONAL_RESTART_CONTRACT.md)
