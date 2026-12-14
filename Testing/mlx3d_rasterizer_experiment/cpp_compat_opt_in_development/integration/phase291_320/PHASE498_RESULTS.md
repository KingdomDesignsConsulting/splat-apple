# Phase 498 · Room at 6,144 learned points

## 498 · Learned Room population

Use the [498 workflow](PHASE498_WORKFLOW.md) with the first audited F map, original Phase 326 training staging and Phase 475G audit. The 6,144 distinct initial landmarks include the unchanged 4,096-row prefix. All 255 training views, calibration, sampler and 75,202,560 target bytes matched. Initial maximum work was 418,621 nominal and 423,141 padded, with zero depth spill. No development or final access.

- Preparation `d791f86da2d59cd85d15dd45c3563f3e72ff578c292cb0b4fed7e280e6386568`
- CPU preflight `8b260218a1ee5878c7e479603c3fa5f4825b7254e0764611deae58d3bcbb96f9`
- [491 control](PHASE491_RESULTS.md) `c39956025852d543f2da5948dcb81fcbd2d28bfaf34cc966770e6e921cb0c154`
- Four fresh workers `bf3efa0dadf36acc3d3b0675b35133a0601d03f58a69a8b30860f41eb530dca7`
- Independent audit log `6cdeca89e264378fd6cdc42538d4f2d0e75cdb455b4a96aa96d03c9186e88821`

## Results

| Step | Prunable | Cloned | Split | Pruned | End rows | Next ID |
|---|---:|---:|---:|---:|---:|---:|
| 120 | 455 | 86 | 42 | 128 | 6144 | 6314 |
| 240 | 836 | 44 | 84 | 128 | 6144 | 6526 |

Both policy calls changed identities. The no-op case remains untested. Uninterrupted 0–255 and 0–239 plus cold 239–255 produced identical checkpoint bytes across all 19 fields (`8df56ce7fdb20ae94d4cf6bf7772cf3da9be91663b3cbb4764bc8a4900845070`) and loss 0.20205795764923096. Separate train-0251 preview matched at 186,360 interactions. Float SHA-256 `28d3cb6ddcaf31e5dbabd1943cfa5fe0c1adebdb24c18d5894498a94c4ef208c`.

| Bytes | Original 491 v3 | 498 |
|---|---:|---:|
| Prepared storage | 75,466,544 | 75,581,232 |
| Sampled active plus cache | 2,771,665,158 | 4,932,281,426 |
| MLX peak | 132,265,359 | 159,421,207 |

510 step and four terminal observations. Minimum free 46%, all eight GPU admission samples 0%, lease closed. Memory figures use separate definitions. No matched speed or quality inference.

## Reproduction

Run prepare_phase498_room.py --original-run STAGED --candidate F --audit G --audit-sha256 PIN --out NEW. Bind ROOM498_PACK, ROOM498_PACK_SHA (report.json) and ROOM498_AUDIT_SHA. Run run_phase498_workflow.py --cpu-preflight --out NEW.json. After review set ROOM498_PREFLIGHT and ROOM498_PREFLIGHT_SHA and run --attest-m4 --out FRESH.json under [491 guards](PHASE491_493_CONTRACT.md).

## Decisions

- 498 · PASS. Cold recovery reproduced both real edits, 19 fields, final loss and preview. Preserve the smaller control.
