# Phase 328 Kitchen fallback cohort

Freeze all 279 registered Kitchen image names into 255 training, 12 development and 12 final views. Each of 12 contiguous filename strata contributes one development and one final image. Within each stratum, separate SHA-256 rankings choose the final image first and the development image from the remaining names. The 255 training views preserve the existing camera schedule denominator. [Pinned metadata manifest](phase328_kitchen_metadata_split.json)

The producer opened two Kitchen dataset files, the COLMAP camera and image metadata. It verified the half-resolution JPEG filename inventory using directory entries. A Python audit hook allowed only those two binary dataset opens during independent regeneration. The producer does not open image pixels, the supplied sparse landmark file, or the legacy poses array. The supplied camera values document metadata provenance. A future map and calibration will come from the 255 training views alone. The development cohort can be localized against that fixed map after audit. The final cohort remains sealed.

The Kitchen wrapper shares Phase 325 image metadata parsing and deterministic partition functions with scoped cohort settings. The pinned Room producer and regenerated Room manifest both matched their original bytes.

From the original project root, run the metadata producer with a fresh output filename:

```sh
cd Phases/active
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
python "$d/freeze_phase328_kitchen_split.py" \
  --scene ../../Scenes/360_v2/kitchen --out /tmp/phase328-kitchen-check.json
cmp /tmp/phase328-kitchen-check.json "$d/phase328_kitchen_metadata_split.json"
```
