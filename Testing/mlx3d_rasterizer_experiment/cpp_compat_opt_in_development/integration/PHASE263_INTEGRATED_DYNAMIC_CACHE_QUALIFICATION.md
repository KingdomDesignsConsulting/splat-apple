# Phase 263 integrated dynamic cache qualification

One independent guarded Metal worker compared the frozen and cached objectives across six image shapes and paired 128-Gaussian practical training. The arbitrary image VJP check used 6 shapes. The largest image-VJP absolute difference was 0. The parameter gradients across repeated steps stayed within the existing numerical tolerances.

| Parameter group | Maximum absolute gradient difference |
|---|---:|
| means | 5.58794e-09 |
| scales | 2.03727e-10 |
| quaternions | 2.67391e-10 |
| opacities | 1.16415e-10 |
| sh_coeffs | 9.82254e-11 |

The contract exercised three clone/split/prune transactions, repeated empty selections and injected rollback. The comparison used shared explicit operations to test state mapping. Phase 262 allowed each objective to select its own edits and observed different trajectories. The bounded cache evicted 5 entries in the recovery fixture.

The version-two checkpoint restored stored state exactly. A newly created cache rebuilt moments on the next target. Next RGB matched bitwise and the maximum next-state absolute difference was 2.38419e-07. This establishes the tested next-step contract and does not establish identical long trajectories. These results support an opt-in numerical experiment. Phase 262's real-scene quality results keep it out of the selected dynamic baseline.

The verified limit was 35% with two readings at least two seconds apart. Peak admitted GPU was 26% and minimum free memory was 74%.

[Worker audit](qualification_evidence/phase261_290/phase263-audit.json)
