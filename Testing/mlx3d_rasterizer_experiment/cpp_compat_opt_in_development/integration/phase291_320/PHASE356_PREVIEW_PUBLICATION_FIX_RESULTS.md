# Phase 356 preview completion marker follows directory sync

The preview publisher now syncs its new output directory and the parent directory before linking the completion receipt. It syncs the output directory again after linking the receipt and attempts to remove the receipt if this last sync fails. Existing outputs remain exclusive. The PNG stays available when a directory operation fails after the PNG link.

The authenticated Phase 345 synthetic checkpoint provided the descriptor and parameters for an eight-case CPU publication matrix. The publisher encoded a deterministic synthetic RGB frame through the real PNG writer. Its successful PNG, decoded RGB and receipt matched the previous normal output byte for byte.

| Fault | CLI exit | Public outputs after child exit |
| --- | ---: | --- |
| SIGKILL before receipt link | −9 | PNG only |
| SIGKILL after receipt link | −9 | Exact PNG and valid receipt |
| PNG or receipt file sync fails | 1 | Output directory absent |
| Output or parent directory sync fails before marker | 1 | PNG only |
| Output directory sync fails after marker | 1 | PNG only after successful marker withdrawal |

The 15-test preview CPU suite passed in an isolated checkout. A regression injects `EIO` at each of the three directory sync calls and checks the actual operation order and output members. Post-marker process death was separately checked using the actual child signal and bytes on disk. A concurrent reader can observe the receipt between linking and withdrawal. A failure during withdrawal can leave the receipt visible after exit. Persistence after sudden power loss is outside this qualification.

[Previous ordering result](PHASE356_PREVIEW_PUBLICATION_FAULT_FINDINGS.md) · [Corrected readback](phase356_preview_fix_readback.json)

From the updated checkout using the pinned interpreter and Phase 345 private test fixture:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
input="$p/phase345-corrected-streams-20261209-165311_artifacts/synthetic_spill_128x32x16_2_resumed.private"
python "$d/phase291_320/verify_phase356_preview_fix.py" --source "$input" --out "$p/phase356-corrected-preview-$(date +%Y%m%d-%H%M%S).json"
python -m unittest discover -s tests -p test_preview_checkpoint.py
```
