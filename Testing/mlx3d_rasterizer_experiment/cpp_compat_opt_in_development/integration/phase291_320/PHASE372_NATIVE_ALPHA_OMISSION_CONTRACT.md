# Verify proposed alpha omissions on two frozen native lists

Run one supervised M4 worker using the exact private P368 projected arrays for Kitchen camera 49 and Room camera 138. Authenticate both captures and the parent report. The inputs are the captured means, conics, opacity, colors, stable row IDs, and original ordered tile lists. The worker reads zero source images and zero target pixels.

The CPU preparation uses the conservative P370 half-cutoff model on the native float32 inputs. Keep the original normalized depth and membership order. The existing cap applies to the original full list, including the proposed omissions. The CPU freeze binds both original and survivor lists. Survivors retain their exact relative order and receive updated tile offsets.

| Native list | Original interactions | Proposed omissions | Candidate integer pixels | Known active controls |
| --- | ---: | ---: | ---: | ---: |
| Kitchen 49 | 668,797 | 382,290 | 97,866,240 | 1 interaction, 256 pixels |
| Room 138 | 64,085 | 18,856 | 4,827,136 | 16 interactions, 4,096 pixels |

The diagnostic Metal kernel calls the original projected compositor's `alpha_for` helper for every real image pixel in each nominated tile. There is one thread per nominated interaction. Each thread records its maximum alpha, number of pixels evaluated, number at or above the comparator threshold, and number of nonfinite values. The test includes each retained P368 witness tile as a positive control. The controls remain in both forward lists. Require all their pixels to reach the threshold and require every proposed omission to remain below it. Check the returned pixel counts against the clipped raster rectangles. This directly checks the helper without transmittance limiting.

Use the unchanged projected forward kernel on the original and survivor lists under identical captured arrays, raster, and background. Require the two complete native float32 RGB frames to be byte-identical. Save the helper outputs and frames privately with source-safe digests. The production planner and renderer source remain unchanged. No optimizer or backward work runs.

The inherited lease requires two readings at or below 15%, at least 20% free system memory, the existing thermal guard, and the 6 GiB cache and 13 GiB live-plus-cache limits. The single worker processes both captures serially and samples resources before and after the diagnostic evaluations. Report observed dispatch costs as diagnostics for these exact inputs. The result covers two captured forward lists and the shared alpha helper. Candidate construction overhead, global equivalence, backward behavior, and native throughput would require further evidence.

[CPU proposal freeze](phase372_cpu_preflight.json) · [Numerical bound](PHASE370_CONSERVATIVE_ALPHA_FEASIBILITY.md) · [Native capture lineage](PHASE368_REAL_SCENE_MEAN_VJP_RESULTS.md)

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export PHASE372_PHASE368_REPORT="$p/phase368-real-scene-mean-vjp-20261209-173152.json"
python "$d/run_phase372_native_alpha_omission.py" --cpu-preflight --out "$p/phase372-preflight-$(date +%Y%m%d-%H%M%S).json"
python "$d/run_phase372_native_alpha_omission.py" --attest-m4 --out "$p/phase372-native-alpha-omission-$(date +%Y%m%d-%H%M%S).json"
```
