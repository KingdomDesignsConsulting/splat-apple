# Splat-Apple

Splat-Apple implements 3D Gaussian Splatting on macOS with MLX and PyTorch. The default branch provides COLMAP scene loading, training entry points, Python and native rasterizers, and viewers. The qualification campaigns use separate experimental branches and targeted M4 workloads.

- [Project status](docs/PROJECT_STATUS.md) describes the qualified forward renderers and opt-in training candidates.
- [Repository layout](docs/README.md) explains the source, scripts, tests, and local storage.
- [Qualification index](docs/QUALIFICATION_INDEX.md) links to campaign reports, audits, and reproduction instructions.
- [Branch registry](docs/BRANCH_REGISTRY.md) records published branch roles and retained evidence.

## Setup on Apple Silicon

Use Python 3.13 and the pinned [dependencies](requirements.txt). The Conda environment name below is a local label. Use the candidate's reproduction guide for its exact dependency and hardware setup.

```sh
conda create -n gs-mps python=3.13 -y
conda activate gs-mps
python -m pip install -r requirements.txt
```

From the repository root, build the native extensions for the backend you plan to use. These builds require the macOS compiler and SDK.

```sh
# MLX
python setup_mlx.py build_ext --inplace

# PyTorch
python setup.py build_ext --inplace
```

## Train from a COLMAP scene

Provide the dataset and select the image subdirectory used by that scene. The native rasterizer uses `--rasterizer cpp`. The default is `python`. PyTorch defaults to the MPS device.

```sh
python train_mlx.py --data_dir /path/to/colmap-scene --img_folder images_8 --rasterizer cpp
python train_torch.py --data_dir /path/to/colmap-scene --img_folder images_8 --device mps --rasterizer cpp
```

For a 360-degree scene that needs normalization, pass `--normalize`. Run the scene launchers from the repository root and adjust the dataset path inside each launcher to match your local files.

```sh
sh scripts/train_fern.sh
sh scripts/train_pinecone.sh
sh scripts/train_room.sh
sh scripts/train_trex.sh
```

## Benchmark on your hardware

```sh
PYTHONPATH=. python tests/benchmark_mlx_vs_torch.py --num_runs 10
```

The historical benchmark script uses local datasets. See the script for its data-path assumptions. GPU-dependent checks require Apple Silicon with an available Metal or MPS device.

## Historical Fern measurements

These figures were originally reported for the tested Apple M4, using the Fern scene with 10,091 Gaussians. They are historical steady-state readings for the listed implementations. The relative figures use the historical PyTorch Python measurement as a baseline. See [project status](docs/PROJECT_STATUS.md) for current qualification boundaries.

| Backend | Implementation | Speed (Steady-State) | Speedup |
| :--- | :--- | :--- | :--- |
| **MLX** | **C++ Metal (GPU-Resident)** | **~38.50 it/s** | **45.8x** |
| **PyTorch** | **C++ (GCD)** | **~10.60 it/s** | **12.6x** |
| **MLX** | Pure Python (Reference) | ~1.15 it/s | 1.3x |
| **PyTorch** | Pure Python (Reference) | ~0.84 it/s | 1.0x |

**Fern Scene**

![Training Progress Fern](docs/media/fern_training.gif)

**Pinecone Scene**

![Training Progress Pinecone](docs/media/pinecone_training.gif)

**Room Scene**

![Training Progress Room](docs/media/room_training.gif)

**T-Rex Scene**

![Training Progress T-Rex](docs/media/trex_training.gif)
