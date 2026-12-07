# Phase 231 evaluation provenance and recovery

The [evaluation manifest](qualification_evidence/phase231_260/phase231_evaluation_manifest.json) records two distinct studies. The Gaussian fixtures derive from the supplied COLMAP maps. The separate Triangle Splatting study derives from a fresh training-only map.

## Gaussian evaluation

The 12-view development replays use the original Phase 230 camera selection and nine training views. The expanded 20-view baseline uses fifteen training views and five evaluation views. Fern has only 20 registered views. The manifest records image hashes, original camera models, fitted pinhole intrinsics, normalized world-to-camera transforms and the deterministic training order. Fern's SIMPLE_RADIAL images use the legacy centered-pinhole approximation during this replay. Both sets use seeded point selection, fixed initial scale and opacity, Lanczos resize, black background, SH0, and unmasked RGB metrics. Existing sparse maps have no training-only reconstruction audit. These are development splits for comparisons within Splat-Apple.

## Separate Triangle Splatting Bonsai study

The independent point-track audit verified 937,260 observations over 132,065 points. All observations reference a registered training image and a valid keypoint index. A total of 3,379 tracks use distinct keypoints from a repeated training image, with zero duplicate image/keypoint pairs and zero held-out observations. [Track audit](qualification_evidence/phase231_260/phase231_sparse_tracks.json)

The CPU audit directly parsed the training sparse map, matched all 255 registered image names to the train split, and rehashed its model files. The 37 reserved photos belong to the separate localization record. The audit checked every one of the 3,000 completed sampler iterations and all 11 complete sampler rounds. The evaluator stores the 12 fixed diagnostic training views and all 37 reserved views under distinct keys. PnP uses final photo pixels against the fixed training landmarks to establish camera poses. The result measures interpolation within the supplied undistorted acquisition.

The original and independent reload output reports agree exactly, as do the six image file hashes. The Phase 231 audit verified those retained files without launching a new GPU evaluation.

| Evaluation group | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|
| 12 diagnostic training views | 26.52 dB | 0.8501 | 0.2452 |
| 37 reserved views | 25.67 dB | 0.8299 | 0.2627 |

The audit reconstructed the pre-prune evaluation checkpoint from the post-prune resumable checkpoint and the existing patch. It verified each SHA-256 against the recorded value.

| Local file | SHA-256 |
|---|---|
| `resume_3000.pt` | `4aaddefebd1e23ef708835eb9b23e263e43f25418922ad18dee8ee577f3c0af3` |
| `preprune_3000.from_resume.zst` | `547d7543178115bd0f8b21545b9004fa73940198ec346db70193db7c45475763` |
| `preprune_3000.pt` | `f5c405bfdfe192a8c14bf1c8eef83ba1ab4b41703e87aedefc6e61c90f1cd2f8` |

Reproduce the audit from the new Splat-Apple worktree using the locally available Triangle Splatting study:

```sh
B=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
python "$B/phase231_evaluation_manifest.py" --triangle-root '../triangle-splatting' --out "$TMPDIR/phase231_manifest.json"
```

Only metadata and checksums belong to the shared archive. The original 276,454-triangle production model and the private reconstruction files stay in place. The production head-to-head is blocked because the located records do not include that model evaluated on the exact 37-view protocol. Triangle renderer latencies are descriptive measurements from a separate implementation and workload.
