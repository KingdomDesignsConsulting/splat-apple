# Directional Room recovery and corrected preview

Phase 380 passed on Apple M4. A fresh directional v4 Room trainer restored at step 239 and advanced two steps. The resumed endpoint matched uninterrupted step 241 byte for byte, including the model envelope and all 19 parameter, optimizer and lineage tensors. Both runs saw the same 241 ordered camera exposures from a prepared set of 251 training views.

The run authenticated the Phase 358 step-121 model and carried its five parameter arrays into a fresh optimizer and lineage. The Room worklist on the first actual training step used camera 138, selected parameter rows 298 and 2209, and processed 32 selected interactions and 37,032 replay visits. The observer recorded 52 directional-active updates and 189 ordinary updates, with the last activation at step 238. The respective peaks were 11 selected rows, 32 interactions and 37,032 visits. [Frozen Room fixture](phase380_directional_fixture_readback.json) · [Run contract](PHASE380_DIRECTIONAL_ROOM_RESTART_CONTRACT.md)

| Edit step | Cloned | Split | Pruned | Population after |
| --- | ---: | ---: | ---: | ---: |
| 120 | 83 | 45 | 128 | 4,096 |
| 240 | 87 | 41 | 128 | 4,096 |

The literal corrected preview rendered training camera `train-0138` at 384 × 256 with 147,598 interactions. Its float32 frame digest agreed with both trainer endpoints. The PNG was reopened as RGB and its decoded bytes were hashed separately. Four fresh native children ran serially, including two literal training commands and the literal preview. All eight admission readings were 0% against the 15% ceiling. The lease closed after 59.01 seconds. No raw images, development views or final views were opened. This verifies one deterministic Room trajectory on Apple M4. [Independent CPU auditor](audit_phase380_directional_room_restart.py) · [Machine readback](phase380_directional_room_restart_readback.json)

| Artifact | SHA-256 |
| --- | --- |
| Supervisor report | `e036a37a3019a9f05c230e622e2f89a2c1e404d32e7fe6f9451662e99e0abcdf` |
| Exact step-241 checkpoint | `f229bbb909e871aeb52d88e26f44eb57693bac8f87a21772f41330a425f15518` |
| Float32 rendered frame | `ea1cd465e944953390186272e0908f98a631dc7397d23602920ceb0d34b5f108` |
| Corrected PNG | `e91db8fb7c07a3e49f65943551aa7d04904b3cabfd9c09303df6904731997422` |
| Decoded RGB | `d0aabe2bc1b7ca0f3809295aa3f0b3fb7e55c0b68a2eb23cf9e4ca20238de372` |

The CPU audit reopens the original report, logs, checkpoints, preview and GPU gate receipts, and checks the campaign's 55 source files against tree `946ab679e30d64c0ccfe6237bb49685ef7771044`. The report and fixture basenames below identify the retained private evidence. [Frozen GitHub source](https://github.com/KingdomDesignsConsulting/splat-apple/commit/d849a2293e660dbf933a0db9b8b24538d2a10978)

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
p="$PWD/results/phase291-320"
/opt/homebrew/Caskroom/miniconda/base/envs/splat_apple/bin/python "$d/audit_phase380_directional_room_restart.py" \
  "$p/phase380-directional-room-restart-20261209-181617.json" \
  "$p/phase380-fresh-directional-room-20261209-181200/descriptor.json" \
  --source-tree 946ab679e30d64c0ccfe6237bb49685ef7771044 \
  --source-github-commit d849a2293e660dbf933a0db9b8b24538d2a10978 \
  --report-sha256 e036a37a3019a9f05c230e622e2f89a2c1e404d32e7fe6f9451662e99e0abcdf
```
