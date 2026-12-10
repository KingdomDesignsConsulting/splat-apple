# Splat Apple: 3D Gaussian Splatting on Apple Silicon

This repository provides high-performance implementations of 3D Gaussian Splatting (3DGS) optimized for Apple Silicon (M1/M2/M3/M4). It supports both **MLX** and **PyTorch (MPS)** backends, delivering production-grade speeds that rival discrete GPU setups.

## Performance Highlights (Apple M4)

Benchmarked on the standard **Fern** scene (10,091 Gaussians):

| Backend | Implementation | Speed (Steady-State) | Speedup |
| :--- | :--- | :--- | :--- |
| **MLX** | **C++ Metal (GPU-Resident)** | **~38.50 it/s** | **45.8x** |
| **PyTorch** | **C++ (GCD)** | **~10.60 it/s** | **12.6x** |
| **MLX** | Pure Python (Reference) | ~1.15 it/s | 1.3x |
| **PyTorch** | Pure Python (Reference) | ~0.84 it/s | 1.0x |

**Fern Scene**  
![Training Progress Fern](resources/fern_training.gif)

**Pinecone Scene**  
![Training Progress Pinecone](resources/pinecone_training.gif)

**Room Scene**  
![Training Progress Room](resources/room_training.gif)

**T-Rex Scene**  
![Training Progress T-Rex](resources/trex_training.gif)

---

## Notes on C++ Rasterizer
On C++ mode, the rasterizer is implemented differently between MLX and PyTorch. MLX uses the full Metal Performance Shaders (MPS) framework, while PyTorch uses the GCD framework. This makes MLX able to achieve much higher performance than PyTorch, as it can fully utilize the GPU's parallel processing capabilities.

---

## Installation & Setup

### 1. Environment Setup (Conda)
It is recommended to use **Conda** to manage the environment for this project. 

Create and activate the `splat_apple` environment:
```bash
# Create the environment with Python 3.13
conda create -n splat_apple python=3.13 -y

# Activate the environment
conda activate splat_apple

# Install dependencies
pip install -r requirements.txt
```

### 2. Build MLX Native Extensions (Highly Recommended)
Required for the high-performance `cpp` mode in MLX.
```bash
python setup_mlx.py build_ext --inplace
```

### 3. Build PyTorch C++ Extensions
Required for the optimized `cpp` mode in PyTorch.
```bash
python setup.py build_ext --inplace
```

---

## Running Training

The training scripts are now generic and support any COLMAP-formatted dataset. Use the `--data_dir` flag to specify your dataset path.

### MLX Implementation (Fastest)
The MLX version is designed from the ground up for Apple's Unified Memory Architecture and features a full Metal-resident rasterizer.

```bash
# General usage
python train_mlx.py --data_dir /path/to/dataset --img_folder images_8 --rasterizer cpp

# Example: Fern dataset (LLFF)
python train_mlx.py --data_dir data/nerf_llff_data/fern --img_folder images_8 --rasterizer cpp

# Example: Pinecone dataset (Mip-NeRF 360) with normalization
python train_mlx.py --data_dir data/nerf_real_360/pinecone --img_folder images_8 --rasterizer cpp --normalize
```

### PyTorch Implementation
```bash
# General usage
python train_torch.py --data_dir /path/to/dataset --img_folder images_8 --rasterizer cpp

# Example: Fern dataset
python train_torch.py --data_dir data/nerf_llff_data/fern --img_folder images_8 --rasterizer cpp
```

### Helper Shell Scripts
For convenience, several shell scripts are provided to run training on specific datasets with pre-configured parameters:
```bash
# Train on Fern, Pinecone, Room, or T-Rex
sh train_fern.sh
sh train_pinecone.sh
sh train_room.sh
sh train_trex.sh
```
Note: You may need to edit the `data_dir` path inside these scripts to match your local setup.
---

## Previewing an SH0 checkpoint on Apple Silicon

Use a preview descriptor with an existing version 2 SH0 `.splat` checkpoint and a prepared training or development camera. Use the descriptor SHA-256 from the trusted preparation receipt.

```sh
python -m mlx_gs.preview_checkpoint \
  --descriptor preview.json \
  --descriptor-sha256 "$PREVIEW_DESCRIPTOR_SHA256" \
  --checkpoint model.splat --out preview-result
```

The output directory must be new. Completion produces `preview.png` and `receipt.json` with the checkpoint step, camera, frame hash, and render diagnostics. Replace `--out preview-result` with `--validate-only` to validate the descriptor and checkpoint on CPU and print a JSON receipt.

The original preview descriptor uses `version: 1` and `renderer: "bounded-sh0-v1"`. For the opt-in corrected depth sort, use `version: 2` with `renderer: "bounded-sh0-keyfix-v2"` and authenticate the new descriptor bytes. This renderer saturates a rounded depth bin before it can change a tile ID. Both preview formats read the v2 SH0 checkpoint codec. A checkpoint from the corrected trainer requires the version-2 preview renderer, and an earlier checkpoint can also be previewed with that renderer. Set `checkpoint_sha256` to the checkpoint's byte hash and `identity` to its expected run identity. The `provenance` object contains `protocol_sha256` and `prepared_sha256` from preparation. The `camera` object contains `id`, `role` (`train` or `dev`), `size` as `[width, height]`, `intrinsics` as `[fx, fy, cx, cy]`, and `w2c` as a row-major 4×4 world-to-camera matrix in the checkpoint's normalized coordinate system. Use integer-pixel-center intrinsics at the specified output size.

Preview uses the bounded SH0 Metal forward renderer. Both versions enforce raster, projection and tile interaction bounds. Version 1 also rejects depths that would overflow its packed tile key.

The CPU command `python -m mlx_gs.export_checkpoint_ply` exports the authenticated checkpoint's five SH0 parameter arrays to binary PLY. It uses the same preview descriptor for authentication. [Exporter command and field mapping](Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE354_CHECKPOINT_PLY_EXPORT.md)

## Prepared SH0 training and resume on Apple Silicon

The prepared trainer accepts a training-only NumPy bundle and a byte-pinned descriptor. Validate these inputs on CPU with `--validate-only`, or train a fixed number of additional steps into a new directory.

```sh
python -m mlx_gs.prepared_train \
  --descriptor train.json --descriptor-sha256 "$TRAIN_DESCRIPTOR_SHA256" \
  --prepared train.npz --steps 119 --out run-119

python -m mlx_gs.prepared_train \
  --descriptor train.json --descriptor-sha256 "$TRAIN_DESCRIPTOR_SHA256" \
  --prepared train.npz --resume run-119/model.splat --resume-sha256 "$CHECKPOINT_SHA256" \
  --steps 2 --out run-121
```

Use the `checkpoint_sha256` from the completed run's receipt for resume. Each completed run has a v2 `model.splat`, a Phase 335-compatible `preview.json`, and a `receipt.json`. The receipt is the completion marker and records the exact views and edits executed, the checkpoint and preview descriptor hashes, and a frame hash measured by rendering the staged checkpoint. If a run is interrupted before its receipt appears, retry into a new directory. Supply `--preview-camera ID` to select a camera. The default is the first view in the prepared sampler.

Create the bundle with `numpy.savez` and eight C-contiguous arrays. Use little-endian float32 for `means` (`N×3`), `scales` (`N×3` log scales), `quaternions` (`N×4` in wxyz order), `opacities` (`N×1` logits), `sh_coeffs` (`N×1×3`), and `W2C` (`V×4×4`). Use little-endian float64 for `intrinsics` (`V×4` in `fx, fy, cx, cy` order) and uint8 for resized RGB `targets` (`V×H×W×3`). Prepare cameras and points in the same normalized world coordinates and use integer-pixel-center intrinsics at the target size. The order of the camera, intrinsics, and RGB rows must match the descriptor's view list.

The descriptor fields are `version: 1`, `backend: "deterministic-sh0-v1"`, `prepared_sha256` for the exact NPZ bytes, `protocol_sha256` from the training-only preparation provenance, `size: [W, H]`, `seed`, `views` as objects containing `id` and `role: "train"`, and `sampler_order` as a permutation of the zero-based view indices. The sampler repeats that permutation across the absolute step count. Hash the descriptor after preparation and use that exact digest for every segment. Its digest is the checkpoint run identity.

The prepared path allows up to 255 views, a 64 MiB bundle, 1,024 pixels per image side, 128–6,144 Gaussians, and 600 total steps. The frozen renderer also enforces the two-million tile interaction cap. Include only training images in the bundle.

## Streamed SH0 training on Apple Silicon

The streamed command reads the same normalized geometry and camera fields from a separate geometry NPZ and reads RGB8 targets from authenticated 16-view shards. The prepared directory contains a storage manifest, geometry, a digested ordered target index, and the shards. The descriptor binds the exact storage manifest bytes. CPU validation authenticates every target. Training authenticates the target it consumes at each step.

```sh
python -m mlx_gs.prepared_train_streamed \
  --descriptor stream.json --descriptor-sha256 "$TRAIN_DESCRIPTOR_SHA256" \
  --prepared prepared-targets --validate-only

python -m mlx_gs.prepared_train_streamed \
  --descriptor stream.json --descriptor-sha256 "$TRAIN_DESCRIPTOR_SHA256" \
  --prepared prepared-targets --steps 119 --out run-119
```

Supply the same descriptor and prepared directory on resume, with `--resume run-119/model.splat` and `--resume-sha256` from its completion receipt. Use a fresh output directory. Version 2 selects `deterministic-sh0-v1` and the original preview. Version 3 selects `deterministic-sh0-keyfix-v2` and a version-2 preview, and includes the backend name and raw descriptor digest in its checkpoint identity. A descriptor change starts a separate run. These descriptors use the same storage layout.

Version 4 selects the experimental `deterministic-sh0-directional-mean-v3` trainer explicitly. It uses the same corrected preview and a distinct checkpoint identity. [Directional backend contract](Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE369_DIRECTIONAL_BACKEND_CONTRACT.md) · [M4 restart qualification](Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE369_DIRECTIONAL_RESTART_RESULTS.md)

Create the stream bundle off-GPU with `python -m mlx_gs.pack_prepared_streamed` from a normalized geometry NPZ and an authenticated ordered training manifest. [Bundle authoring command and source format](Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE350_STREAMED_BUNDLE_AUTHORING.md)

[Recovery after an interrupted run](Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE360_CORRECTED_RUN_RECOVERY.md) · [Storage contract](Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE341_STREAMED_TRAINING_CONTRACT.md) · [Corrected workflow and reproducibility](Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE345_CORRECTED_STREAMED_WORKFLOW.md)

The corrected v3 and experimental directional v4 workflows each have a reproducible offline wheel verified on an M4 with macOS 26 arm64 and CPython 3.13. [Offline build and qualification](Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE359_CONSOLIDATED_WORKFLOW_CONTRACT.md) · [Directional v4 installed results](Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE371_INSTALLED_DIRECTIONAL_RESULTS.md)

## Benchmarking
To compare the performance of all implementations on your specific hardware:
```bash
export PYTHONPATH=$PYTHONPATH:.
python tests/benchmark_mlx_vs_torch.py --num_runs 10
```
