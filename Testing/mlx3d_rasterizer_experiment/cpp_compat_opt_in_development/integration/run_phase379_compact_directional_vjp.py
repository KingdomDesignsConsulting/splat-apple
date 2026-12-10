"""Compare integrated v4 rendering and pullback on two authenticated lists."""
import json
import os
from pathlib import Path
import sys
from time import sleep
from types import SimpleNamespace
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
from run_phase363_reduced_mean_vjp import CACHE_LIMIT, LIVE_CACHE_LIMIT
from run_phase373_compaction_cost_probe import bind_case, digest_array, reports
from run_phase375_integrated_directional_vjp import FIELDS, SELECTED, inputs, world_vjp

STAGE = "379"
PREFLIGHT = "phase291_320/phase379_compact_directional_cpu_preflight.json"
PREFLIGHT_SHA = "a1d1e5a423ad12bc089357a90aa69e1056a48c5a775bbac01a268639416ccd1c"
CONTRACT = "phase291_320/PHASE379_COMPACT_DIRECTIONAL_VJP_CONTRACT.md"
READBACK = "phase291_320/phase373_native_compaction_cost_readback.json"
PINS = {
    READBACK: "f7a3389a884b2c95802134d2876b2d898871dbed629188fee6ec3252e2fa1bb5",
    "run_phase373_compaction_cost_probe.py": "318972a3fcc39f7d388cfb86bca8f5846349a1b7c90b6b30fb8efe14d3cd11bd",
    "run_phase375_integrated_directional_vjp.py": "39f4a1f25eba5d8d230cda153c4d802b0a18e90c4c8fe0d8b0d5ef2daaf81301",
    "../../../../mlx_gs/training/directional_mean.py": "d3e443afb98b6f630ec1416ba0b8cbe95ccf67740fc0bb259c5890ae64ff817b",
    "../../../../mlx_gs/training/deterministic_shape_keyfix.py": "f7e5efa839d321cc8c3ae2bad39e034f1a23caf83b8a08a58e3c211920ba6e5d",
}
REPORTS = {
    "373": "d32e607c57881a86799c5e104cce19ae7d64bdb4625986f5a6adf0fed953c2a7",
    "375": "13416e25fac0d4d7f263a83978a93c9312a8a341eb9d9ff02a9d47b7d0c106fa",
}
ARCHIVES = {
    "kitchen": ("121723eaa4221ca96882a12413e0ee1f9d616d86643af6b86bbfe6fe3752980b",
                "e8959767d18cf03a03aa68e46614708de316ddbeeedea8da5ed229c61434a324"),
    "room": ("4221ae504e9287d0684a54bc5178153b97dd3c55ee638481d2267d0e3f61bce6",
             "c7b9c3726f232447c9dafd04c95f87a525154e4a7023d937efaa5eb7bf7dd1b0"),
}
KINDS = ("loss", "signed")


def retained_report(phase):
    path = Path(os.environ[f"PHASE379_PHASE{phase}_REPORT"]).resolve(strict=True)
    check(digest(path) == REPORTS[phase], f"Phase {phase} report differs")
    return path, json.loads(path.read_bytes())


def archive_for(report, name, expected):
    archive = report.with_name(report.stem + "_artifacts") / name
    check(archive.stat().st_size < 32 * 2**20 and digest(archive) == expected, f"Unexpected archive {name}")
    return archive


def source_case(scene):
    parent, omission = reports()
    data, tiles, certified, witnesses, native_rgb = bind_case(scene, (parent, omission))
    compaction, raw373 = retained_report("373")
    integrated, raw375 = retained_report("375")
    cost = raw373["matrix"]["cases"][scene]
    v4, = [case for case in raw375["matrix"]["cases"] if case["scene"] == scene]
    cost_hash, v4_hash = ARCHIVES[scene]
    check(raw373["status"] == raw375["status"] == "PASS" and
          not raw373["matrix"]["cost_gate_all_scenes"] and raw375["matrix"]["integrated_robustness_gate"] and
          cost["audit_archive_sha256"] == cost_hash and v4["outputs_sha256"] == v4_hash,
          "Report scope or selected archives differ")
    cost_archive = archive_for(compaction, f"phase373_{scene}_audit.npz", cost_hash)
    v4_archive = archive_for(integrated, f"phase375_{scene}_integrated_vjp.npz", v4_hash)
    with np.load(cost_archive, allow_pickle=False) as saved:
        keep, ids, offsets = [saved[field] for field in ("keep_mask", "compact_ids", "compact_offsets")]
        omit = keep == 0
        counts = np.bincount(tiles[~omit], minlength=len(data["offsets"]) - 1)
        check(keep.dtype == ids.dtype == offsets.dtype == np.int32 and keep.shape == data["ids"].shape and
              np.all((keep == 0) | (keep == 1)) and int(omit.sum()) == cost["native_omitted_interactions"] and
              0 < ids.size < data["ids"].size and not np.any(omit & ~certified) and not np.any(omit & witnesses) and
              ids.tobytes() == data["ids"][~omit].tobytes() and
              offsets.tobytes() == np.r_[np.int32(0), np.cumsum(counts, dtype=np.int32)].tobytes() and
              all(saved[key].tobytes() == native_rgb.tobytes() for key in ("original_frame", "candidate_frame")),
              "Compact list differs from its native omission certificate")
    with np.load(v4_archive, allow_pickle=False) as saved:
        check(all(saved[f"actual_{key}"].tobytes() == data[key].tobytes() for key in ("ids", "offsets")) and
              all(saved[f"{kind}_v4_rgb"].tobytes() == native_rgb.tobytes() and
                  np.flatnonzero(saved[f"{kind}_mask"]).tolist() == SELECTED[scene] for kind in KINDS),
              "Prior integrated v4 path or its selected rows differ")
    proof = dict(original_interactions=int(data["ids"].size), compact_interactions=int(ids.size),
                 omitted_interactions=int(omit.sum()), active_memberships_retained=int(witnesses.sum()),
                 original_list_sha256=[digest_array(data[key]) for key in ("ids", "offsets")],
                 compact_list_sha256=[digest_array(array) for array in (ids, offsets)],
                 source_archives_sha256=list(ARCHIVES[scene]), native_rgb_sha256=digest_array(native_rgb))
    capture = parent.with_name(parent.stem + "_artifacts") / f"phase368_{scene}_native.npz"
    return proof, capture, v4_archive, (data["ids"], data["offsets"]), (ids, offsets)


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15 and all(digest(HERE / name) == expected
          for name, expected in PINS.items()), "Phase 379 source or admission differs")
    return [dict(stage=stage, kind="real", workload=scene, density="4096-retained-rows", block=index,
                 mode="v4-original-vs-certified-compact", seed=368, gpu_ceiling=GPU_CEILING,
                 source_archives_sha256=list(ARCHIVES[scene]))
            for index, scene in enumerate(ARCHIVES)]


def same_bytes(left, right):
    return left.shape == right.shape and left.dtype == right.dtype and left.tobytes() == right.tobytes()


def compared_fields(left, right):
    check(left.dtype == right.dtype == np.float32 and left.shape == right.shape, "Unexpected VJP output")
    finite = bool(np.isfinite(left).all() and np.isfinite(right).all())
    differing = int(np.count_nonzero(left.view(np.uint32) != right.view(np.uint32)))
    return dict(exact=differing == 0, changed_float32_elements=differing, finite=finite,
                max_abs=float(np.max(np.abs(left.astype(np.float64) - right))) if finite else None)


def diagnostic(mx, directory, scene):
    from mlx_gs.training import deterministic_shape_keyfix as v4, directional_mean

    proof, capture, previous, original, compact = source_case(scene)
    check(proof == json.loads((HERE / PREFLIGHT).read_bytes())["cases"][scene], "Frozen CPU proof differs")
    real_plan, real_pullback = v4.tile_plan, directional_mean.pullback
    archive, cases = {}, {}
    with np.load(capture, allow_pickle=False) as native, np.load(previous, allow_pickle=False) as reference:
        width, height, pose, intrinsics, values = inputs(scene, native)
        view = SimpleNamespace(W=width, H=height, W2C=mx.array(pose), fx=float(intrinsics[0]),
                               fy=float(intrinsics[1]), cx=float(intrinsics[2]), cy=float(intrinsics[3]))
        params = list(map(mx.array, values))
        for kind in KINDS:
            upstream = mx.array(native[f"{kind}_upstream"])
            run_records = {}
            for arm, expected in (("original", original), ("compact", compact)):
                plans, pullbacks = [], []

                def record_plan(*args):
                    planned = real_plan(*args)
                    plans.append(tuple(map(np.asarray, planned)))
                    if arm == "original":
                        return planned
                    return tuple(map(mx.array, expected))

                def record_pullback(*args, **kwargs):
                    results = real_pullback(*args, **kwargs)
                    pullbacks.append((args, results))
                    return results

                with (patch.object(v4, "tile_plan", side_effect=record_plan),
                      patch.object(directional_mean, "pullback", side_effect=record_pullback)):
                    image, gradients = world_vjp(mx, v4.render, params, view, upstream, directional=True)
                fields = dict(zip(("rgb", *FIELDS), (image, *gradients), strict=True))
                archive.update({f"{kind}_{arm}_{field}": value for field, value in fields.items()})
                evidence = dict(
                    planners=len(plans), pullbacks=len(pullbacks),
                    exact_original_plan=len(plans) == 1 and all(
                        same_bytes(left, right) for left, right in zip(plans[0], original, strict=True)
                    ),
                    exact_replay_list=False, exact_replay_upstream=False, selected_rows=[],
                    exact_retained_mask=False, exact_retained_direct=False,
                    exact_selected_means_from_pullback=False,
                )
                if len(pullbacks) == 1:
                    arguments, outputs = pullbacks[0]
                    mask, direct = map(np.asarray, outputs)
                    evidence.update(
                        exact_replay_list=all(same_bytes(np.asarray(left), right)
                                              for left, right in zip(arguments[3:5], expected, strict=True)),
                        exact_replay_upstream=same_bytes(np.asarray(arguments[1]), native[f"{kind}_upstream"]),
                        selected_rows=np.flatnonzero(mask).tolist(),
                        exact_retained_mask=same_bytes(mask, reference[f"{kind}_mask"]),
                        exact_retained_direct=same_bytes(direct, reference[f"{kind}_direct"]),
                        exact_selected_means_from_pullback=same_bytes(gradients[0][mask], direct[mask]),
                    )
                    archive[f"{kind}_{arm}_mask"], archive[f"{kind}_{arm}_direct"] = mask, direct
                run_records[arm] = evidence
                check(mx.get_active_memory() + mx.get_cache_memory() <= LIVE_CACHE_LIMIT, "Phase 379 memory cap")
            comparisons = {
                field: compared_fields(archive[f"{kind}_original_{field}"], archive[f"{kind}_compact_{field}"])
                for field in ("rgb", *FIELDS)
            }
            baseline = {field: same_bytes(archive[f"{kind}_original_{field}"], reference[f"{kind}_v4_{field}"])
                        for field in ("rgb", *FIELDS)}
            wiring = all(record["planners"] == record["pullbacks"] == 1 and
                         record["selected_rows"] == SELECTED[scene] and
                         all(record[name] for name in (
                             "exact_original_plan", "exact_replay_list", "exact_replay_upstream",
                             "exact_retained_mask", "exact_selected_means_from_pullback",
                         )) for record in run_records.values())
            accepted = (wiring and all(baseline.values()) and
                        run_records["original"]["exact_retained_direct"] and
                        run_records["compact"]["exact_retained_direct"] and
                        all(item["exact"] and item["finite"] for item in comparisons.values()))
            cases[kind] = dict(runs=run_records, comparisons=comparisons, exact_phase375_baseline=baseline,
                               wiring_pass=wiring, accepted=accepted)
    output = directory / f"phase379_{scene}_v4_compact_vjp.npz"
    with output.open("xb") as stream:
        np.savez(stream, **archive)
    return dict(scene=scene, source=proof, cases=cases, outputs_sha256=digest(output),
                accepted=all(case["accepted"] for case in cases.values()),
                prepared_target_pixel_reads=0, raw_source_image_reads=0, optimizer_updates=0)


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected Phase 379 worker")
    expected = json.loads((HERE / "phase291_320/wheels.json").read_bytes())
    actual = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
    check(actual == expected and not actual["missing"], "Unexpected probe dependencies")
    check(digest(HERE / PREFLIGHT) == PREFLIGHT_SHA, "Phase 379 CPU proof hash differs")
    import mlx.core as mx

    mx.set_cache_limit(CACHE_LIMIT)
    before = resource(mx)
    try:
        with mx.stream(mx.gpu):
            result = diagnostic(mx, args.out.parent, job["workload"])
        result["resources"] = [before, resource(mx)]
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums={"native_outputs": result["outputs_sha256"]}))
    return 0


def summarize(rows, stage):
    cases = [item["result"] for item in indexed(rows, jobs(stage)).values()]
    return dict(cases=cases, exact_v4_rgb_and_pullback_gate=all(case["accepted"] for case in cases),
                timing_claim=False, image_pixel_reads=0, optimizer_updates=0)


def main():
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        cases = {}
        for scene in ARCHIVES:
            proof, capture, _, _, _ = source_case(scene)
            with np.load(capture, allow_pickle=False) as native:
                inputs(scene, native)
            cases[scene] = proof
        check("mlx.core" not in sys.modules, "CPU preflight imported MLX")
        write_report(args.out, dict(status="PASS", jobs=jobs(STAGE), cases=cases, image_pixel_reads=0))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Both compact-list scenes must run fresh")
    sources = (*PINS, CONTRACT, PREFLIGHT, "phase291_320/wheels.json",
               "run_phase334_kitchen_final.py", "run_phase363_reduced_mean_vjp.py",
               "run_phase368_real_scene_mean_vjp.py", "run_phase372_native_alpha_omission.py",
               "phase291_320/phase368_mean_vjp_reference.py",
               "phase291_320/phase373_compaction_probe_metal.py",
               "../../../../mlx_gs/training/bounded_tiles_keyfix.py",
               "../../../../mlx_gs/training/deterministic_shape.py", "../../../../mlx_gs/training/differentiable.py",
               "../../../../mlx_gs/renderer/projected_metal.py", "../../../../mlx_gs/renderer/projection.py")
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, sources)


if __name__ == "__main__":
    raise SystemExit(main())
