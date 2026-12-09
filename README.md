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

The JSON descriptor uses `version: 1` and `renderer: "bounded-sh0-v1"`. Set `checkpoint_sha256` to the checkpoint's byte hash and `identity` to its expected run identity. The `provenance` object contains `protocol_sha256` and `prepared_sha256` from preparation. The `camera` object contains `id`, `role` (`train` or `dev`), `size` as `[width, height]`, `intrinsics` as `[fx, fy, cx, cy]`, and `w2c` as a row-major 4×4 world-to-camera matrix in the checkpoint's normalized coordinate system. Use integer-pixel-center intrinsics at the specified output size.

Preview uses the bounded SH0 Metal forward renderer. It rejects unsupported dimensions, interaction counts, and camera depths that would overflow the renderer's packed tile keys.

## Benchmarking
To compare the performance of all implementations on your specific hardware:
```bash
export PYTHONPATH=$PYTHONPATH:.
python tests/benchmark_mlx_vs_torch.py --num_runs 10
```
