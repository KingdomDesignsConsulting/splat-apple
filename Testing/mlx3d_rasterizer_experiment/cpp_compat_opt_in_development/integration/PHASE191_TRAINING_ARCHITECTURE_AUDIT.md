# Phase 191 training architecture audit

The training entry points are train_mlx.py and train_torch.py. The MLX CLI reads COLMAP cameras and source images through mlx_gs.io.colmap, reuses the Torch-side raw reader, builds Gaussians, and applies separate MLX Adam instances to the five parameter arrays. The CLI chooses a training camera with Python random, synchronizes the iteration, exports progress RGB and writes a final PLY. PLY contains scene fields without Adam moments, step, or sampler state. This trainer uses a fixed population.

~~~text
COLMAP + images -> parameter tree and fixed cameras -> MLX projection
 -> discrete tile expansion and depth ordering -> rasterized RGB
 -> L1 + DSSIM -> image cotangent -> compositing VJP -> MLX projection VJP
 -> means, log-scales, wxyz quaternions, opacity logits, SH DC -> MLX Adam
~~~

| Backend | Gradient and data movement |
|---|---|
| MLX Python | Standard autodiff through projection and compositing; host scalar sizing, NumPy tile-boundary search, and a 1,024-contributor tile cap. |
| Legacy MLX cpp | Native Metal forward and backward through a NumPy bridge and synchronized Metal command buffers. It returns projected means, four conic entries, activated opacity and RGB gradients. The backward stores at most 256 contributors. Forward excludes the contributor that crosses the stop threshold; backward records it first. Background cotangent is absent. |
| Torch Python | Torch autograd with MPS preference; detaches membership and sorting. |
| Torch cpp and MPS wrappers | Native backward source exists and is separate from the MLX backend. The caller had Torch 2.10.0, but no installed native extension was identified. The campaign uses a matched MLX comparison because training equations and Adam defaults vary between frameworks. |
| Qualified cpp-compatible forward and Phase 155 | Forward-only qualification. Host validation, discrete scheduling, state mutation and native kernels do not specify a training VJP. |

The legacy MLX extension builds from the existing Objective-C++ source with Nanobind 2.11.0. The historical README training numbers did call backward and optimizer code, but the benchmark hardcodes a private dataset path, initializes each framework independently, and the MLX timed boundary only explicitly evaluates loss and the means array. Treat the reported ratios as historical rather than equivalent current training-step measurements.

The verified physical host was Mac16,10 with 24 GiB and macOS 26.7.3. The caller used Python 3.13.15. The qualification workers used pinned MLX/MLX-Metal 0.32.4, MLX3D 0.3.0, NumPy 2.4.2, Pillow 13.0.0 and tqdm 4.70.1. The accepted experimental design keeps projection and Adam in MLX and replaces only the native compositing primitive and VJP.
