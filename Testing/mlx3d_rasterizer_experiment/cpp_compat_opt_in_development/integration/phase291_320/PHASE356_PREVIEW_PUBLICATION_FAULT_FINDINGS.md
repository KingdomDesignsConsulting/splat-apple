# Phase 356 preview publication fault evidence

The Phase 345 preview CLI and PNG publisher ran on CPU with an authenticated version-2 corrected preview descriptor and a 128-Gaussian checkpoint. A small deterministic float frame isolated publication from Metal. The source pin is the original Phase 345 preview module. Each probe used a fresh output directory. The controller signals only its own child at an exact publisher handshake. The I/O probes inject `EIO` against the specific file or directory descriptor while preserving the real PNG writes, links and other sync calls.

| Fault | CLI exit | Visible output |
| --- | ---: | --- |
| None | 0 | PNG and valid completion receipt |
| SIGKILL before receipt link | −9 | PNG only |
| SIGKILL after receipt link | −9 | PNG and valid completion receipt |
| PNG file sync fails | 1 | Output directory absent |
| Receipt file sync fails | 1 | Output directory absent |
| Output directory sync fails | 1 | PNG and valid completion receipt |
| Parent directory sync fails | 1 | PNG and valid completion receipt |

Every visible PNG decoded to the exact expected RGB bytes. Every visible receipt matched the control receipt byte for byte and authenticated the PNG. All same-path CLI retries on existing directories refused without changing either file. The two directory sync failures expose a successful completion receipt while the command reports failure. The existing preview publisher links the receipt before syncing both directories.

The direct process death probes describe visibility to surviving processes. These probes do not measure what survives power loss.

Phase 348 training already synchronizes its output directory and parent before linking the receipt. Apply that order to previews in a separately pinned change. Sync the output directory again after linking the marker, and attempt to withdraw the marker if this sync fails. Verify that pre-marker and final-sync errors leave PNG only, and retain the observed post-marker SIGKILL semantics. Reuse a receipt-last helper only if both callers preserve existing directory and error behavior. Any rollback can itself encounter an I/O failure. Report that case explicitly if stricter guarantees are evaluated later.

[CPU readback](phase356_cpu_preview_publication_readback.json)

From the active checkout at the frozen Phase 345 module bytes, use the pinned interpreter and existing private synthetic checkpoint.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
input="$p/phase345-corrected-streams-20261209-165311_artifacts/synthetic_spill_128x32x16_2_resumed.private"
python "$d/phase291_320/phase356_preview_publication_faults.py" --source "$input" --out "$p/phase356-cpu-preview-faults-$(date +%Y%m%d-%H%M%S).json"
```
