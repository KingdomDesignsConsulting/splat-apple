# Phase 36–40 autonomous investigation, 2026-10-20

Start with [the engineering report](deliverables/ENGINEERING_REPORT.md).

The CPP-compatible geometry candidate is validated on 14 image-regression cases,
with paired performance checks across trained, normal, displaced, and 1.6M
scenes on cameras 0 and 72. Twenty-four bounded jobs completed successfully;
the longest took 34.86 seconds. Each had a 115-second hard deadline.

CPP compatibility is an opt-in proposal. Independent EWA and original 3D ray
checks show why matching CPP is not a universal rendering-correctness goal.
Production source and installed MLX3D were not changed.

- `deliverables/`: report, proposed patches, summary JSON/CSV, image comparisons,
  exact-image checks, and patch dry-run validation.
- `logs/`: exact commands, terminal output, duration and status, and later source snapshots.
- `final_camera*/`, `011_final_*` through `018_final_*`: 14 regression cases,
  floating-point images, PNGs, emitted shaders, and numerical metrics.
- `019_termination_control/`, `023_accuracy_camera0/`: near-CPP accuracy checks.
- `coverage_truth_400k/`, `coverage_truth_700k/`: native CPP coverage ablations and
  independent float64 projected-Gaussian checks.
- `024_ray_geometry/`: original 3D Gaussian support along camera rays.
- `020_paired_performance/`: 20 randomized paired timing rounds per regression case.
- `021_repaired_phase35/`, `022_repaired_phase32/`: repaired diagnostics rerun with
  RuntimeWarnings treated as errors.
- `original_diagnostics/`: archived original diagnostic scripts, changes, and hashes.

For a fresh run, follow the command in the report and choose new log/result
directories. Activate `gs-mps`; set `PYTHONPATH` to the parent experiment folder
and the splat-apple repository root. GPU access is required. Scripts and helper
versions are recorded in the result files and logs. Do not apply the proposed
production patches without reviewing the rendering-policy decision in the report.
