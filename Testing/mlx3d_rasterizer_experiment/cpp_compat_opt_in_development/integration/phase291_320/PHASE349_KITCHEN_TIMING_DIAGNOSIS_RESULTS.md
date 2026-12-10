# Phase 349 native route parity failure

The M4 timing probe stopped at the frozen world-gradient agreement check. The atomic and deterministic routes reached exact RGB and loss agreement at the failing comparison. Two components of a 12,288-element gradient exceeded the absolute tolerance of 8e−6 plus the relative tolerance of 3e−4.

| Row and component | Atomic | Deterministic | Absolute difference |
| --- | ---: | ---: | ---: |
| 4056, 1 | −0.0038819741 | −0.0038980623 | 1.6088132e−5 |
| 4056, 2 | 0.0020594993 | 0.0020688493 | 9.3500e−6 |

The log identifies the row and components. It lacks the parameter-field name. The five logged resource checks locate the failure in the third camera case, training index 243, given the frozen order and paired checks around each case. Row 4056 has stable Gaussian ID 5051. The independent CPU projection on camera 243 places it just beyond the 0.01 near cutoff at depth 0.0118003. Its covariance condition number is about 86,551 and determinant about 2.95e13 in float64. This makes float32 projection and derivative conditioning worth isolating. It leaves the responsible arithmetic path unresolved.

The sole worker entered at consecutive 0% readings under the shared 15% admission ceiling and the supervisor released the lease. The worker produced no verified timing matrix or sorting decision. The earlier elapsed-time cap remains in force. A follow-up diagnostic can identify the named gradient and compare both native routes to an independent float64 oracle under a fixed tile list and signed cotangent.

[Acceptance contract](PHASE349_KITCHEN_TIMING_DIAGNOSIS_CONTRACT.md) · [Failure readback](phase349_kitchen_timing_failure_readback.json)
