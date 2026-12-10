# Paired directional update cost on two Kitchen cameras

Two isolated M4 workers each measured seven alternating pairs from the same prepared camera, initial 4,096 parameters and fresh Adam state. Every timed interval starts after session materialization and ends after synchronous forward, backward and optimizer evaluation. The separate untimed proof confirmed zero directional worklist calls on train-0000 and one selected row with 310 tile visits on train-0049. All paired forward and loss bytes, all unaffected gradient and updated parameter bytes, and route-local whole result signatures agreed with their qualified references. The selected mean gradient changed on train-0049.

| Camera | v3 median step | v4 median step | Median paired v4/v3 | Measured paired range | Observed MLX peak v3 / v4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary train-0000 | 78.839 ms | 79.041 ms | 1.00471× | 1.00129–1.03227× | 357.91 / 357.91 MiB |
| Active train-0049 | 73.794 ms | 77.581 ms | 1.05217× | 1.04776–1.05614× | 339.22 / 352.55 MiB |

The active camera's median ratio is 0.22 percentage points above the earlier 1.05 elapsed context. Its observed memory peak was 13.33 MiB above v3. These are two fresh-state camera measurements, with the ratio computed within each measured pair before taking its median. Broad workload throughput and separate historical gates require their own evidence.

Independent CPU readback verified all 46 frozen source bindings, both worker stamps and all measured durations, then recomputed the ratios and memory peaks. Both workers held the shared lease and had 0% readings at both admissions under the 15% ceiling. They read one authenticated prepared frame each and published no checkpoints.

[Paired experiment contract](PHASE374_DIRECTIONAL_THROUGHPUT_CONTRACT.md) · [Source-safe native readback](phase374_directional_throughput_readback.json) · [Qualification of the measured fixture](PHASE369_DIRECTIONAL_RESTART_RESULTS.md)
