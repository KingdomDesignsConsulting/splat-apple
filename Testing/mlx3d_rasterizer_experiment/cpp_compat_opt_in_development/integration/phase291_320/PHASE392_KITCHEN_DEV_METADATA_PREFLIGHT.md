# Phase 392 Kitchen development camera preflight

**CPU metadata and geometry preflight passed.** This establishes a separate route to a 640×480 Kitchen development comparison using the Phase 376 v4 fixture. Two CPU invocations produced byte-identical receipts. They read no training target bytes, development images or final images. A negative test using the actual Room descriptor failed the identity check before producing a receipt.

- The 12 independently localized Phase 330 development cameras match the original Phase 331 seed-20402 development metadata and normalized world-to-camera matrices exactly.
- The 255 training transforms and all five initial parameter arrays in the pinned Phase 341 store match the Phase 331 seed-20402 archive. At 640×480 every development camera rederives the common fixed training calibration exactly.
- The earlier 256×192 Kitchen quality timings remain historical. A new compact-loss comparison requires a separate 640×480 protocol, a development-only target pack, synchronized training timings and snapshot scoring. All 12 final roles are excluded from that comparison.

From `Phases/active` with CPython 3.13.15 and the existing Splat-Apple dependencies:

```sh
umask 077
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
python "$d/preflight_phase392_kitchen_dev_quality.py" \
  --out "results/phase291-320/phase392-kitchen-metadata-$(date -u +%Y%m%d-%H%M%S).json"
```

Private receipt SHA-256 `cfbafe8840af15cec5ddf669041e6e5bac768c7ca70b25b0b255f63045e013c5`.

[Phase 330 pose evidence](phase330_kitchen_development_readback.json) · [CPU preflight](../preflight_phase392_kitchen_dev_quality.py)
