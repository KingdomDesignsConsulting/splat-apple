# Directional Room recovery across two edits

Phase 375 verified the actual integrated directional branch on the frozen Room camera 138 and two selected rows. This campaign starts a **fresh** v4 run from the authenticated Phase 358 step-121 parameter tensors, with fresh Adam state, lineage and a distinct Room preparation identity. It measures training activation and checkpoint recovery on the independent Room scene.

## Frozen Room input

- Source Phase 358 v3 model SHA-256: `4880844e568b0db37c264179eb87a17d2728956fcc10406a6ae40f36977369d2`.
- Retain all 4,096 parameter rows and same 251 generated RGB8 training targets at 384 × 256. Copy the authenticated target index and its shard bytes. Retain the original camera matrices, intrinsics, view IDs and role order.
- Camera 138 leads the sampler. The remaining 250 entries retain their original relative order. Seed is 38001. CPU prepared-only validation opens all target frames.
- The authored directional v4 descriptor SHA-256 is `5fb3d5fe6590a05533ca34b37360b30af90a6a83ab025338a200486955348633`.

## Guarded sequence

| Worker | Training segment |
| --- | --- |
| Uninterrupted public-function reference with test-owned worklist observer | 0 → 241 |
| Literal prefix | 0 → 239 |
| Literal resume | 239 → 241 |
| Literal corrected preview | 241 |

Each one of the four workers starts an independent child under the existing serial lease, 15% two-reading GPU admission, resource and thermal guards, two-million interaction and replay-visit limits and 240-second child deadline. A test-owned observer confirms the **actual first** directional update uses exactly saved parameter array rows 298 and 2209, with 32 interactions already materialized by the production worklist. It returns the production worklist unchanged. Exact uninterrupted versus literal endpoint provides a separate observer parity check.

Require exact camera exposure, nonempty edits 120 and 240 and the complete edit records, bit-identical model bytes and all 19 tensors, and matching loss, internal preview descriptor and float32 frame digest. Authenticate the corrected public train-0138 preview and decoded PNG. No raw photos, development or final roles are opened. Preserve any failed campaign. The scope is one fresh Room initializer and one deterministic trajectory checked both ways.

## Reproduction

From the frozen active tree, use fresh output paths for preparation and results.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
py=/opt/homebrew/Caskroom/miniconda/base/envs/splat_apple/bin/python
export PHASE380_ROOM_FIXTURE="$p/phase380-fresh-directional-room"
"$py" "$d/prepare_phase380_directional_room.py" --input-root "$p" --out "$PHASE380_ROOM_FIXTURE"
"$py" "$d/run_phase380_directional_room_restart.py" --cpu-preflight --out "$p/phase380-room-preflight-$(date +%Y%m%d-%H%M%S).json"
"$py" "$d/run_phase380_directional_room_restart.py" --attest-m4 --out "$p/phase380-directional-room-restart-$(date +%Y%m%d-%H%M%S).json"
```

[Room v3 fixture source](PHASE358_PORTABLE_ROOM_RESULTS.md) · [Integrated directional proof](PHASE375_INTEGRATED_DIRECTIONAL_VJP_RESULTS.md) · [Frozen Room CPU receipt](phase380_directional_cpu_preflight.json)
