# Experimental adaptive training API

Use `mlx_gs.training.adaptive_session.AdaptiveSession` explicitly from the experiment branch. The qualified scope is an Apple M4 host with Python 3.13.15, MLX and MLX-Metal 0.32.4 and NumPy 2.4.2. The session uses the Phase 200 projected native compositor and a separable float32 loss. Source is pinned at `2aed0f9d5977ec06f3000fa606b9ffd6970b0906`.

## Training

Construct the session with a mapping of contiguous, finite float32 MLX arrays and a caller-defined fixture identity. Hash the inputs, camera and sampler configuration, and intended source version into the identity when reproducible resume is required.

| Field | Shape | Representation | Adam learning rate |
|---|---|---|---:|
| `means` | N × 3 | World-space positions | 0.00016 |
| `scales` | N × 3 | Log axis scales | 0.005 |
| `quaternions` | N × 4 | wxyz rotation | 0.001 |
| `opacities` | N × 1 | Opacity logits | 0.05 |
| `sh_coeffs` | N × 1 × 3 | SH degree zero RGB | 0.0025 |

`Camera(W,H,fx,fy,cx,cy,W2C)` takes integer dimensions, fixed scalar pixel intrinsics and a float32 4×4 world-to-camera transform. Targets are float32 H×W×3 in [0,1]. Arbitrary input RGB values, lens distortion and trainable camera intrinsics fall outside qualification. The session uses black background. Initialize from a registered point cloud or supply your own parameters. The tested real initializer used COLMAP points, 8-bit RGB divided by 255, a constant −2.9 log-scale and −0.25 opacity logits.

`session.step(target,camera)` returns loss, the pre-update image and the five gradients. It applies one Adam step per field. The objective is 0.8 L1 + 0.2 DSSIM with an 11×11 zero-padded Gaussian window. Differentiation is first order and follows the current accepted contributors and fixed tile list. Discrete visibility, sort order, alpha thresholds and early termination are stop-gradient decisions. Floating-point accumulation order can vary. The session rejects nonfinite computed state and restores Adam state on step failure.

## Resource and checkpoint contract

Image width and height are individually capped at 1,024. The planner allows up to 100,000 points and rejects actual lists above 2,000,000 interactions before expansion. These are source guardrails. The measured upper configuration is 50,000 points at 512×512 for ten steps. Production-size recommendation requires independent qualification for scene density, resolution, and system memory.

`session.save(path)` writes a new data-only version-one NPZ after optimizer initialization and refuses overwrite. Save and load support 1–8,192 Gaussians. `AdaptiveSession.load(path, identity)` validates size, schema, identity, field shapes, finiteness and optimizer protocol. It restores parameters, moments and Adam step counters. The caller owns camera sampling and any RNG state. A fixed-order sampler can resume from `session.steps`. The format stores no dynamic IDs, densification statistics or pruning decisions.

Dynamic edits, appearance above SH0, fp16, multiview batch stepping, trainable cameras, higher-order derivatives and end-user packaging are outside this API. [Qualification and private installation](ADAPTIVE_TRAINING_QUALIFICATION_GUIDE.md)
