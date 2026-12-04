# Phase 192 training performance baselines

| Seed | First complete ms | Warm median ms | it/s | Loss first → last | Held-out PSNR initial → final | Peak MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 19201 | 1834.81 | 33.25 | 30.1 | 0.00803 → 0.00228 | 36.36 → 47.27 | 215.67 |
| 19202 | 37.53 | 30.42 | 32.9 | 0.00768 → 0.00214 | 37.05 → 47.17 | 215.67 |

Two fresh admitted workers used the existing Python MLX trainer on 16 Gaussians and 32×32 images. Each completed 12 cyclic steps on three cameras and evaluated a fourth held-out view. Initial arrays, cameras and target images are checksum-bound. Complete step timing includes synchronized parameters, Adam state, image, loss, PSNR and gradient norms.

Separate warmed diagnostic medians in milliseconds, ordered by seed, are [{'forward_ms': 11.567, 'loss_and_image_gradient_ms': 2.263, 'regenerated_forward_and_vjp_ms': 27.135, 'optimizer_ms': 2.069}, {'forward_ms': 9.405, 'loss_and_image_gradient_ms': 2.416, 'regenerated_forward_and_vjp_ms': 26.021, 'optimizer_ms': 1.839}]. The VJP probe regenerates its forward pass. The loss probe includes the image cotangent. Dataset-loading and checkpoint costs are measured separately in Phase 200 on the matched integration workloads. No cross-framework speed ratio is inferred.

[Baseline evidence](qualification_evidence/phase191_200/audit192.json).
