# Phase 262 dynamic target-cache integration

Sixteen fresh workers tested all four cells over two independent Fern blocks and two Bonsai blocks. Each matched block checked exact initial parameter, target, camera and RGB identities. The 600-step runs started with 4,096 Gaussians at 256×192 and used 15 training and five development evaluation views. Sequence and seeds were predetermined. Dynamic cells used the original 120-step interval, 128 growth budget and 6,144 point cap.

| Scene and block | Fixed elapsed Δ | Dynamic elapsed Δ | Dynamic held PSNR Δ | Dynamic held SSIM Δ |
|---|---:|---:|---:|---:|
| bonsai 0 | -12.55% | -7.21% | -0.8593 dB | -0.009557 |
| bonsai 1 | -5.81% | -4.91% | -0.4468 dB | -0.013946 |
| fern 0 | -16.88% | -18.51% | +0.3258 dB | +0.003757 |
| fern 1 | +6.34% | -8.66% | -0.1516 dB | +0.001944 |

Each delta compares cached with frozen within the same population policy. Dynamic edit count trajectories differed between objectives in every block. The cache used 26,542,080 retained target bytes in each of the real-scene runs. Peak allocator measurements vary by cell and should be read with the audit rather than inferred from the retained target size.

The cached objective reduced elapsed time for all dynamic blocks but lowered Bonsai endpoint PSNR and SSIM in both seeds. Fern's PSNR direction changed with seed. Keep the combined runtime experimental and retain the frozen objective for subsequent dynamic policy comparisons. The fixed-population cache had three elapsed improvements and one regression. This campaign does not revise its prior narrow qualification.

The sampled thresholds at 21.571 dB on Fern and 12.938 dB on Bonsai are observed upper bounds when attained. An unattained bound remains null. The existing COLMAP development split does not prove training-only reconstruction. Population effects and target-cache timing cannot be added to predict transfer.

Admission peaked at 22% and free memory was at least 67%. No workers were reused.

[Worker audit](qualification_evidence/phase261_290/phase262-audit.json) · [Matched contrasts](qualification_evidence/phase261_290/phase262-contrasts.json)
