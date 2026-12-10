# Phase 343 corrected depth-key training core

**PASS on Apple M4.** The opt-in training core qualified on three 32 × 16 synthetic scenes and resumed through its first scheduled population edit in one process. The physical worker used Git tree `3eaee79fa127eb4b61e9346fc0b11ab3ed20b4d5`, published at `3f65e5893bbfa572fd9da3a3b45b0c10d02f9679`. Both the signed-gradient contract and the population-edit contract passed.

| Fixture | Legacy → corrected sorted IDs | Maximum RGB change from legacy | Maximum corrected RGB error | Maximum signed-gradient error |
| --- | --- | ---: | ---: | ---: |
| Ordinary depth range | [1, 0] → [1, 0] | 0 | 6.16e−8 | 1.22e−7 |
| Even-tile spill | [0, 1] → [1, 0] | 0.300556 | 8.62e−8 | 1.22e−7 |
| Odd-tile wrap | [0, 1] → [1, 0] | 0.062866 | 1.09e−7 | 5.04e−7 |

Error columns give absolute maxima rounded upward against the float64 reference. The gradient comparison covers means, scales, quaternions, opacities and SH coefficients under a signed image cotangent. Ordinary RGB and all five gradients matched the legacy implementation bit for bit. Both affected cases matched the reference ordering, and their gradients changed in every field. Repeated corrected evaluations were bitwise identical on all three fixtures.

At step 119, four interactions remained and the legacy and corrected plans still differed. Restoring the corrected checkpoint under its version-bound identity reproduced the live continuation. Step 120 split both parents, taking the population from two to four with next ID six. Step 121 used the second view. At both steps the live and restored sessions produced identical RGB, loss, all gradients and complete checkpoint bytes. The backend rejected the bare legacy identity.

One fresh worker ran under the 15% admission ceiling with two 0% GPU readings. Minimum sampled free memory was 54% and peak MLX active memory was 406,168 bytes. The result qualifies the internal backend on these fixtures. Public CLI recovery across processes, reconstruction quality and training at scene scale require separate evidence.

The compact readback records the checksums of the original receipt, worker report, worker log, three native captures, exact training descriptor and checkpoints. The worker report matched its embedded copy and the retained files matched the recorded hashes. [Readback](phase343_keyfix_training_summary.json) · [Independent native audit](phase343_keyfix_training_independent_readback.json) · [Acceptance contract and reproduction](PHASE343_KEYFIX_TRAINING_CONTRACT.md)
