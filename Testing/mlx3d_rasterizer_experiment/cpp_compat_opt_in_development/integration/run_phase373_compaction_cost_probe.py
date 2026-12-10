"""Guard a post-planner alpha-bound/compaction cost study on fixed native inputs."""
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np

import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase297_replay import check, resource
from run_phase334_kitchen_final import GPU_CEILING, shared_admission
from run_phase372_native_alpha_omission import CAPTURES, FIELDS, REPORT_368

DOC = HERE / "phase291_320"
sys.path.insert(0, str(DOC))
from phase373_compaction_probe_metal import kernels as experimental_kernels


STAGE = "373"
TILE = 16
GROUP = 128
PAIRS = 6
NET_RATIO_LIMIT = .95
CACHE = 6 * 2**30
LIVE_CACHE_LIMIT = 13 * 2**30
REPORT_372 = "08c4105b4e422370ecdbb081aa41cd184c4b8923104375bafd462c6b8b180259"
PROVENANCE = {
    "phase291_320/phase372_native_alpha_omission_readback.json": "c119dc3c89a7d8f17398b2c0fcf1c1f7f73519e30be39dd21fd3981c1f66c61a",
    "phase291_320/phase373_cheap_alpha_bound_readback.json": "2b991e8ffd4fb49e0ab9498eccade0e4df6985f4f7c9e7b772b4212f67435cda",
    "phase291_320/audit_phase373_cheap_alpha_bound.py": "1a1bd04c96a64a6467b6a0a0783a560ed1efcc4bc261dc088ca6e019546f7a61",
    "../../../../mlx_gs/renderer/projected_metal.py": "e1ada0a3073a8d2d325986bd8873051e9ba498e4db89dc242eece462a195b706",
}
CONTRACT = "phase291_320/PHASE373_COMPACTION_COST_CONTRACT.md"
PREFLIGHT = "phase291_320/phase373_cpu_preflight.json"
PREFLIGHT_SHA = "d85ac63a967d5b461d9b070720abfb4bcd580e1a7f41d5eff64cc022cd8f26c9"


def digest_array(value):
    return sha256(value.tobytes()).hexdigest()


def reports():
    parent = Path(os.environ["PHASE373_PHASE368_REPORT"]).resolve(strict=True)
    omission = Path(os.environ["PHASE373_PHASE372_REPORT"]).resolve(strict=True)
    check(digest(parent) == REPORT_368 and digest(omission) == REPORT_372, "Fixed list parents differ")
    return parent, omission


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15 and all(digest(HERE / path) == checksum
                                                       for path, checksum in PROVENANCE.items()),
          "Phase 373 source or admission policy differs")
    reports()
    return [dict(stage=stage, kind="real", workload="post-planner-compaction-cost", density="two-projected-captures",
                 block=0, mode="six-alternating-pairs", seed=368, gpu_ceiling=GPU_CEILING)]


def bind_case(name, report_paths):
    parent, omission = report_paths
    plan = json.loads(omission.read_bytes())["matrix"]["cases"][name]
    captured = parent.with_name(parent.stem + "_artifacts") / f"phase368_{name}_native.npz"
    tested = omission.with_name(omission.stem + "_artifacts") / f"phase372_{name}_alpha_and_frames.npz"
    checksum, (width, height), total, stable, witness_n = CAPTURES[name]
    check(digest(captured) == checksum == plan["source_capture_sha256"] and
          digest(tested) == plan["output_archive_sha256"] and plan["exact_native_forward_rgb"] and
          plan["native_alpha_all_below_cutoff"] and plan["active_controls_all_reached_cutoff"],
          "Native projected or alpha archive differs")
    with np.load(captured, allow_pickle=False) as source:
        data = {key: source[key] for key in (*FIELDS, "ids", "offsets", "stable_ids")}
    ids, offsets = data["ids"], data["offsets"]
    check(ids.dtype == offsets.dtype == np.int32 and ids.shape == (total,) and 0 < total <= 2_000_000 and
          digest_array(ids) == plan["original_ids_sha256"] and
          digest_array(offsets) == plan["original_offsets_sha256"],
          "Baseline membership, offset identity or charged cap differs")
    tiles = np.repeat(np.arange(len(offsets)-1, dtype=np.int64), np.diff(offsets))
    encoded = (tiles<<32) | ids.astype(np.int64)
    with np.load(tested, allow_pickle=False) as source:
        baseline = source["original_frame"]
        entries = source["entries"]
        adaptive = ~source["active_controls"]
        proof_keys = (entries[adaptive, 0].astype(np.int64)<<32) | entries[adaptive, 1].astype(np.int64)
        check(not np.any(source["counts"][adaptive, 1:]) and
              np.all(source["maximum_alpha"][adaptive] < np.float32(1/255)) and
              digest_array(baseline) == plan["original_frame_sha256"],
              "Previously verified native omissions changed")
    certified = np.isin(encoded, proof_keys)
    witnesses = data["stable_ids"][ids] == stable
    check(int(certified.sum()) == plan["proposal_interactions"] and int(witnesses.sum()) == witness_n and
          not np.any(certified & witnesses) and baseline.shape == (height, width, 3) and baseline.dtype == np.float32,
          "Novel geometry or lost positive witness")
    return data, tiles, certified, witnesses, baseline


def check_budget(mx):
    check(mx.get_active_memory() + mx.get_cache_memory() <= LIVE_CACHE_LIMIT,
          "Diagnostic exceeded the MLX live/cache bound")


def captured_stages(mx, name, data, native, experimental):
    _, (width, height), original_count, _, _ = CAPTURES[name]
    means, conics, opacity, colors, ids, offsets = map(mx.array, (data[k] for k in (*FIELDS, "ids", "offsets")))
    factors_kernel, keep_kernel, scatter = experimental
    spec = mx.array([width, height, TILE], dtype=mx.uint32)
    bg = mx.zeros((3,), dtype=mx.float32)
    row_count, tiles = means.shape[0], offsets.shape[0]-1
    row_spec = mx.array([row_count], dtype=mx.uint32)
    entry_spec = mx.array([original_count], dtype=mx.uint32)
    mx.eval(means, conics, opacity, colors, ids, offsets, spec, bg, row_spec, entry_spec)

    def render(members, edges):
        frame, = native(inputs=[means, conics, opacity, colors, members, edges, bg, spec],
                        output_shapes=[(height, width, 3)], output_dtypes=[mx.float32],
                        grid=(width*height, 1, 1), threadgroup=(GROUP, 1, 1))
        return frame

    def reference():
        result = render(ids, offsets)
        mx.eval(result)
        return result, None

    def candidate():
        factors, = factors_kernel(inputs=[conics, opacity, row_spec], output_shapes=[(row_count, 7)],
                                  output_dtypes=[mx.float32], grid=(row_count, 1, 1), threadgroup=(GROUP, 1, 1))
        keep, = keep_kernel(inputs=[means, factors, ids, offsets, spec], output_shapes=[(original_count,)],
                            output_dtypes=[mx.int32], grid=(tiles*GROUP, 1, 1), threadgroup=(GROUP, 1, 1))
        prefix = mx.concatenate([mx.zeros((1,), dtype=mx.int32), mx.cumsum(keep)], axis=0)
        size = int(prefix[-1].item())  # This dynamic allocation fence is inside every timed candidate.
        check(0 < size <= original_count, "Invalid compacted list size")
        compact, = scatter(inputs=[ids, keep, prefix, entry_spec], output_shapes=[(size,)],
                           output_dtypes=[mx.int32], grid=(original_count, 1, 1), threadgroup=(GROUP, 1, 1))
        edges = prefix[offsets]
        result = render(compact, edges)
        mx.eval(result, keep, compact, edges)
        return result, (keep, compact, edges)

    return {"baseline": reference, "candidate": candidate}


def case(mx, name, inputs, native, experimental, out):
    data, tiles, authenticated_skips, witness, baseline_rgb = inputs
    operations = captured_stages(mx, name, data, native, experimental)
    expected_sha = digest_array(baseline_rgb)
    original, _ = operations["baseline"]()
    filtered, structure = operations["candidate"]()
    original_frame, filtered_frame = np.array(original), np.array(filtered)
    mask, ids, offsets = map(np.array, structure)
    check(mask.dtype == np.int32 and np.all((mask == 0) | (mask == 1)), "Non-binary native mask")
    omitted = mask == 0
    keep = ~omitted
    counts = np.bincount(tiles[keep], minlength=len(data["offsets"])-1)
    expected_offsets = np.r_[np.int32(0), np.cumsum(counts, dtype=np.int32)]
    scope_pass = (int(omitted.sum()) > 0 and not np.any(omitted & ~authenticated_skips) and
                  not np.any(omitted & witness) and ids.tobytes() == data["ids"][keep].tobytes() and
                  offsets.tobytes() == expected_offsets.tobytes())
    rgb_pass = original_frame.tobytes() == filtered_frame.tobytes() == baseline_rgb.tobytes()
    archive = out / f"phase373_{name}_audit.npz"
    with archive.open("xb") as stream:
        np.savez(stream, keep_mask=mask, compact_ids=ids, compact_offsets=offsets,
                 original_frame=original_frame, candidate_frame=filtered_frame)
    check(scope_pass and rgb_pass, "Omission escaped validated native alpha scope, order, or RGB parity")
    mask_sha, ids_sha, offsets_sha = map(digest_array, (mask, ids, offsets))
    del original, filtered, structure
    samples = []
    for i in range(PAIRS):
        order = ("baseline", "candidate") if i % 2 == 0 else ("candidate", "baseline")
        pair = {"order": order}
        for mode in order:
            start = perf_counter()
            rendered, structure = operations[mode]()
            pair[mode+"_seconds"] = perf_counter()-start
            check(digest_array(np.array(rendered)) == expected_sha, "Timed RGB differs")
            if structure is not None:
                check(tuple(digest_array(np.array(value)) for value in structure) == (mask_sha, ids_sha, offsets_sha),
                      "Timed order or mask differs from its native alpha certificate")
            del rendered, structure
            check_budget(mx)
        samples.append(pair)
    ratio = median([row["candidate_seconds"]/row["baseline_seconds"] for row in samples])
    return dict(original_cap_charged_interactions=len(mask), native_omitted_interactions=int(omitted.sum()),
                exact_rgb=True, all_native_omissions_in_phase372=True, active_witness_memberships_retained=int(witness.sum()),
                raw_kept_mask_sha256=mask_sha, compact_ids_sha256=ids_sha, compact_offsets_sha256=offsets_sha,
                native_frame_sha256=expected_sha, audit_archive_sha256=digest(archive), timed_pairs=samples,
                baseline_median_seconds=median([row["baseline_seconds"] for row in samples]),
                candidate_median_seconds=median([row["candidate_seconds"] for row in samples]),
                paired_ratio_median=ratio, scene_cost_gate=ratio <= NET_RATIO_LIMIT)


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected Phase 373 native job")
    wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
    check(wheels == json.loads((DOC / "wheels.json").read_bytes()) and not wheels["missing"], "Dependency inventory differs")
    check(digest(HERE / PREFLIGHT) == PREFLIGHT_SHA, "Frozen Phase 373 preflight differs")
    import mlx.core as mx
    from mlx_gs.renderer.projected_metal import kernels as compositor

    mx.set_cache_limit(CACHE)
    resources, cases = [resource(mx)], {}
    try:
        with mx.stream(mx.gpu):
            bound = experimental_kernels(mx)
            forward, _ = compositor()
            path = reports()
            for name in CAPTURES:
                cases[name] = case(mx, name, bind_case(name, path), forward, bound, args.out.parent)
                resources.append(resource(mx))
    finally:
        sleep(4)
    result = dict(cases=cases, cost_gate_all_scenes=all(record["scene_cost_gate"] for record in cases.values()),
                  cost_gate_ratio=NET_RATIO_LIMIT, projection_replayed=False, original_planner_invoked=False,
                  target_pixel_reads=0, source_image_reads=0, optimizer_updates=0, resources=resources)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()), result=result,
                               output_checksums={name: record["audit_archive_sha256"] for name,record in cases.items()}))
    return 0


def summarize(rows, stage):
    result, = indexed(rows, jobs(stage)).values()
    return result["result"]


def main():
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    plan = jobs(STAGE)
    if args.cpu_preflight:
        paths = reports()
        cases = {}
        for name in CAPTURES:
            data, _, certified, witness, baseline = bind_case(name, paths)
            cases[name] = dict(raw_interactions=len(data["ids"]), verified_native_skip_upper_bound=int(certified.sum()),
                               protected_witnesses=int(witness.sum()), baseline_rgb_sha256=digest_array(baseline))
        check(not any(name == "mlx" or name.startswith("mlx.") for name in sys.modules), "CPU path loaded MLX")
        write_report(args.out, dict(status="PASS", jobs=plan, cases=cases, pairs=PAIRS, paired_ratio_maximum=NET_RATIO_LIMIT))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Native study requires one fresh worker")
    check(digest(HERE / PREFLIGHT) == PREFLIGHT_SHA, "Frozen Phase 373 preflight differs")
    sources = (*PROVENANCE, CONTRACT, PREFLIGHT, "phase291_320/phase373_compaction_probe_metal.py",
               "phase291_320/wheels.json",
               "run_phase372_native_alpha_omission.py", "run_phase334_kitchen_final.py", "run_phase297_replay.py",
               "run_phase181_matched_capacity.py")
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, sources)


if __name__ == "__main__":
    sys.exit(main())
