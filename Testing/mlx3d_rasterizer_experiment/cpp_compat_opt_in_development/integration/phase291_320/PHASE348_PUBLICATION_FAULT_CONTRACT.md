# Phase 348 process death during prepared training publication

A published run consists of a checkpoint, preview descriptor and final receipt. The receipt binds the model and descriptor digests, camera and rendered frame hash. An exclusive output directory may contain one or both inputs before publication completes. Consumers must verify the final receipt and its referenced members. A retry from a trusted checkpoint uses a fresh output path if the failed producer already created the original directory.

## CPU process model

The controller starts one child at a time. Only the child installs operation hooks and each hook waits at its named operation. The controller sends SIGKILL directly to that child and waits for its exit before inspecting the requested output path. The CPU model uses the real Phase 342 step-119 checkpoint and actual serializer, authenticated preview reader, publication and filesystem operations. The preview descriptor is replayed from that checkpoint and the rendered frame is synthetic.

| Stopping point | Public files after child death | Retry observed |
| --- | --- | --- |
| First checkpoint header write to private temporary file | Output directory absent | Exact same-path CPU publication |
| Before staged preview render | Output directory absent | Exact same-path CPU publication |
| After exclusive output mkdir | Empty directory | Same-path public CLI rejected |
| After model link | Model only | Same-path public CLI rejected |
| Immediately before receipt link | Model and preview | Same-path public CLI rejected |
| Immediately after receipt link, before final directory fsync | Model, preview and receipt | Same-path public CLI rejected |

The two receipt-link cases bracket the publication decision. A SIGKILL checks filesystem state visible to surviving processes. Persistence following power loss requires separate evidence. Unpublished private staging directories can survive process death. The test owns its temporary parent and cleans it after inspecting the public outputs.

The CPU receipt records checks on each public file set, exact agreement with a completed CPU control, and public streamed CLI validation of the step-119 checkpoint and all 255 training views from the after-marker case. [CPU evidence](phase348_cpu_publication_fault_readback.json)

## Native campaign acceptance

Use the qualified corrected streamed training fixture, public step-119 checkpoint and uninterrupted step-121 result from Phase 345. Authenticate those source artifacts before dispatch. Run each physical CLI process serially under the inherited GPU lease and 15% ceiling. Inject faults only in a test child running the application's public entry point. Reference and recovery executions use the unmodified public CLI.

1. Recover step 119 into a fresh control directory, execute the step-120 population edit and authenticate the checkpoint, receipt and preview.
2. Repeat from step 119 in another process. Kill immediately before the receipt link. Require the exact control model and preview, absent receipt and rejection of a same-path retry without altering either file.
3. Repeat from step 119 and kill immediately after the receipt link. Require correct receipt binding, step, edit, camera, preview frame and loss. Compare the public outputs to the control, allowing only elapsed training time to differ in the receipt. The marker can be observed even though the process never reported success.
4. Validate the committed checkpoint with the public CLI under its version-bound descriptor, reject a mismatched resume hash, and resume into a new directory. Compare complete step-121 checkpoint bytes, preview descriptor, preview frame, step, population, view and last loss to the Phase 345 uninterrupted reference. Authenticate all 19 tensors through the original codec. The original checkpoint and incomplete output must remain unchanged.

Public output inventories accept exactly the named regular files. No private staging paths enter the published evidence.

The CPU pilot used the pre-Phase-345 publication source in Git tree `3af1c120b3ea763405d0aa2f44b93430b1fa2f1b`. The native runner verifies the corrected production source SHA-256 values from the Phase 345 GitHub tree `eb9d459bbf6791c409c90b0af83018a61b6ed402`. It also verifies the exact Phase 345 supervisor report and both retained checkpoints before admission.

From the active checkout, set the private fixture and evidence locations and use the pinned project interpreter.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export PHASE345_FIXTURES="$p/phase345-prepared-streams/fixtures"
export KITCHEN_PHASE341_PREPARED="$p/phase341-streamed-kitchen-20261209-163521"
export PHASE348_PHASE345_REPORT="$p/phase345-corrected-streams-20261209-165311.json"
python "$d/run_phase348_publication_faults.py" --cpu-preflight --out "$p/phase348-preflight-$(date +%Y%m%d-%H%M%S).json"
python "$d/run_phase348_publication_faults.py" --attest-m4 --out "$p/phase348-publication-faults-$(date +%Y%m%d-%H%M%S).json"
```
