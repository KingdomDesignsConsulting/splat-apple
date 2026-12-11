# Phase 392 Kitchen development companion

**CPU preparation passed.** The frozen preparation assembled all 12 authenticated Phase 330 development JPEGs into a separate 640×480 RGB8 companion using the Phase 341 resize path. It verified the camera transforms and common intrinsics against the pinned Phase 392 metadata preflight before image access. The companion contains 11,059,200 target bytes. There were exactly 12 development source reads and zero training or final image reads. No GPU worker ran.

A second readback checked the exact manifest roster and every target digest without reopening source images. The private raw companion remains on the host. The trainer continues to use the original training-only fixture.

| Artifact | SHA-256 |
| --- | --- |
| Preflight receipt | `cfbafe8840af15cec5ddf669041e6e5bac768c7ca70b25b0b255f63045e013c5` |
| Companion receipt | `61ec5441a5f526886a0624a6a7a39cf9c276edaa5975999a784efbf499b35f92` |
| Companion manifest | `06418f1200f98ad53764274f6830d65884738ffb73b3044199bc1cbe3d95b167` |
| Concatenated development RGB bytes | `a4b1ca51896be7be52f673a8c71657d503beebeaf005b7ade27d7a460d9c9653` |

Reproduce from `Phases/active` using the pinned Splat-Apple Python 3.13 environment and the frozen source at `4837d3a13863344e6a5db419f7d26f366668f59f`.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
run_id="$(date -u +%Y%m%d-%H%M%S)"
umask 077
python -B "$d/prepare_phase392_kitchen_dev_quality.py" \
  --images ../../Scenes/360_v2/kitchen/images_2 \
  --out "$p/phase392-kitchen-companion-$run_id"
```

[Metadata preflight](PHASE392_KITCHEN_DEV_METADATA_PREFLIGHT.md) · [Frozen experiment protocol](PHASE392_KITCHEN_TIME_TO_QUALITY_CONTRACT.md)
