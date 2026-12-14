"""Reprofile the fixed forward, compact pullback and subgroup tile route on two scenes."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import phase140_gpu_lease as lease
import phase412_gpu_admission as guard
import run_phase407_subgroup_profile as subgroup
import run_phase410_filter_cost as cost
from phase291_320 import phase387_loss_candidate as compact, phase409_fixed_filter as fixed
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase297_replay import check, resource

prior = subgroup.prior
recovery = subgroup.compact.recovery
STAGES = {"kitchen": "417", "room": "418"}
CONTRACT = "phase291_320/PHASE417_418_FIXED_FILTER_PROFILE_CONTRACT.md"
SOURCES = tuple(dict.fromkeys((Path(__file__).name, CONTRACT, "phase412_gpu_admission.py",
                             *subgroup.SOURCES, *cost.SOURCES)))
WHEEL = "91bec1b0076ec5a4fa7b7c27f5f7a0534b8004f801e27be527f2b4ecd1f0be4c"
ARCHIVES = {
    "kitchen": (
        ("phase407-kitchen-20261214-075803.json", "c8d3f2420c675e5de59d15bdf868e059ac70cbda29e0c06b68301ef3a46a8ed6"),
        ("phase410-kitchen-20261214-080240.json", "8f4dbacda5b503c9c06800db36e50aca4f6ac4124149ed47c9dfba11c49d713a"),
        ("phase416-kitchen-20261214-085439.json", "35d2d0b3d451e9125dd5ec324e1a5e4fee63b424afaf8de7fa2d640e75eafec5")),
    "room": (
        ("phase408-room-20261214-075803.json", "6ce0b198db7160f1c88f87375877116bcc766a78a689bf88b73ee085fcd242bf"),
        ("phase411-room-20261214-080240.json", "630d0f055066f6d2bc5232924b3fdcd4825fbcb37aae46d73c81a915fcead1b2"),
        ("phase415-room-20261214-085203.json", "c8079c94d1378e8f5a63df88738e5ed34fb9d19776b95c0a292479fdd5f00a09")),
}


def archive(scene, index):
    name, sha = ARCHIVES[scene][index]
    path = Path(os.environ["PHASE384_P383_REPORT"]).resolve(strict=True).parent / name
    count = 2 if name.startswith("phase415") else 1
    with patch.dict(os.environ, PHASE417_CONTROL=str(path)):
        report, directory = recovery.archived_supervisor("PHASE417_CONTROL", sha, name[5:8], count)
    rows = recovery.authenticated_workers(report, directory, lambda job: job["scene"] == scene)
    check(len(rows) == count and report["lock_events"][-1]["event"] == "owner_closed" and
          all(digest(HERE / key) == value for key, value in report["manifest"]["scripts"].items()),
          "Retained source, worker or admission changed")
    return rows, report["matrix"], directory


def binding(scene):
    original = subgroup.binding(scene)[0]
    proof = fixed.cpu_preflight()
    (row,), old, folder = archive(scene, 0)
    (pair,), paired, _ = archive(scene, 1)
    installed, endpoint, _ = archive(scene, 2)
    arm = pair["result"]["job"]
    check(row["result"]["job"] == original and row["result"]["result"] == old and
          old["exact_gate"] and old["kernel_factory_calls"] == 42 and
          paired == cost.summarize([pair], [arm]) and paired["disposition"] == "PASS" and
          arm["candidate_source_sha256"] == digest(Path(fixed.__file__)) and
          arm["control_source_sha256"] == proof["compact_sha256"] and
          all(arm[key] == original[key] for key in ("scene", "seed", "density", "slots", "cameras",
              "descriptor_sha256", "prepared_sha256", "checkpoint_sha256", "tile_source_sha256", "header_sha256")),
          "Historical profile, cost or kernel evidence differs")
    for a, b in zip(old["cases"], paired["cases"], strict=True):
        check(a["case"] == b["case"] and a["camera"] == b["camera"] and
              a["checkpoint_sha256"] == b["baseline_checkpoint_sha256"] == original["checkpoint_sha256"][a["case"]]
              and all(digest(folder / f"profile-{scene}.private/{a['case']}-{suffix}.splat") ==
                      a["checkpoint_sha256"] for suffix in ("full", "instrumented")),
              "Historical camera or checkpoint differs")
    check(endpoint["native_filter_and_tiles_proved"] and endpoint["installed_wheel_sha256"] == WHEEL and
          all(job["filter_proof"] == proof and job["tile_sha256"] == original["tile_source_sha256"] and
              job["wheel_sha256"] == WHEEL for job in (r["result"]["job"] for r in installed)),
          "Installed filter or subgroup pedigree differs")
    job = dict(original, stage=STAGES[scene], workload="fixed-filter-profile", filter_proof=proof,
               candidate_source_sha256=arm["candidate_source_sha256"], installed_wheel_sha256=WHEEL,
               controls=dict(ARCHIVES[scene]))
    return job, original, old, paired


@contextmanager
def observed(scene):
    tiles = subgroup.tiles
    profile = subgroup.profile
    provision, kernel, memory = tiles.candidate_kernels, fixed.kernel, profile.memory
    proof = dict(tile_calls=0, filter_axes=[], allocator_reads=0)
    geometry = (5, 480, 640, 3) if scene == "kitchen" else (5, 256, 384, 3)

    def observed_kernels(stock):
        factor, tile, reduce = provision(stock)
        check(tile is not stock[1], "Unmodified tile kernel")

        def invoke(**kwargs):
            result = tile(**kwargs)
            count = kwargs["inputs"][4].size
            check(0 < count <= 2_000_000 and tuple(result[0].shape) == (count, 17), "Unexpected tile partials")
            proof["tile_calls"] += 1
            return result

        return factor, invoke, reduce

    def axis_kernel(extent, axis):
        check(extent == geometry, "Unexpected filter extent")
        dispatch = kernel(extent, axis)

        def invoke(**kwargs):
            result = dispatch(**kwargs)
            proof["filter_axes"].append(axis)
            return result

        return invoke

    def outside_clock(device):
        proof["allocator_reads"] += 1
        updates = proof["allocator_reads"] // 2
        # Two groups of fourteen full and seven instrumented updates. Each
        # instrumented update also calls the detached loss and image VJP.
        groups, offset = divmod(updates, 21)
        pairs = updates + groups * 7 + max(0, offset - 14)
        check(proof["tile_calls"] == updates and proof["filter_axes"] == list(fixed.AXES) * pairs,
              "Missing or unexpected subgroup or fixed filter dispatch")
        return memory(device)

    with (patch.object(compact, "make_loss", fixed.make_loss), patch.object(fixed, "kernel", axis_kernel),
          patch.object(tiles, "candidate_kernels", observed_kernels), patch.object(profile, "memory", outside_clock),
          patch.object(subgroup, "host_guard", guard.host_guard)):
        yield proof
    check(proof["allocator_reads"] == 84 and proof["tile_calls"] == 42 and
          proof["filter_axes"] == list(fixed.AXES) * 56, "Incomplete dispatch coverage")


def execute(mx, job, directory):
    expected, original, old, paired = binding(job["scene"])
    check(job == expected, "Unexpected fixed profile job")
    with observed(job["scene"]) as proof:
        result = subgroup.execute(mx, original, directory)
    context = []
    for current, previous, pair in zip(result["cases"], old["cases"], paired["cases"], strict=True):
        check(all(current[k] == previous[k] for k in ("case", "camera", "output_signatures", "checkpoint_sha256")),
              "Profile differs from authenticated subgroup reference")
        context.append(dict(case=current["case"], subgroup_full_ms=previous["full_step"]["median_ms"],
                            subgroup_stages_ms={k: v["median_ms"] for k, v in previous["diagnostic_stages"].items()},
                            fixed_full_ms=current["full_step"]["median_ms"],
                            paired_median_ratio=pair["timing"]["median_paired_ratio"]))
    return dict(result, historical_context=context, dispatch=proof, candidate_source_sha256=job["candidate_source_sha256"])


def worker(args):
    fd = lease.require_inherited_lease()
    job = json.loads(args.worker)
    try:
        expected = binding(job["scene"])[0]
        check(job == expected, "Unexpected fixed profile job")
        wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
        check(wheels == json.loads((HERE / prior.WHEELS).read_bytes()) and not wheels["missing"],
              "Fixed profile dependencies differ")
        guard.host_guard()
        import mlx.core as mx

        mx.set_cache_limit(6 * 2**30)
        before = resource(mx)
        with mx.stream(mx.gpu):
            result = execute(mx, job, args.out.parent)
        result["worker_resources"] = [before, resource(mx)]
        check(lease.require_inherited_lease() == fd, "Fixed profile worker lost the lease")
    finally:
        sleep(4)
    checksum = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=prior.hash_inventory(inventory()), result=result,
                               output_checksums={"result": checksum}))
    return 0


def summarize(rows, matrix):
    row, = prior.indexed(rows, matrix).values()
    result = row["result"]
    check(result["exact_gate"] and result["kernel_factory_calls"] == result["dispatch"]["tile_calls"] == 42
          and result["dispatch"]["filter_axes"] == list(fixed.AXES) * 56 and
          result["dispatch"]["allocator_reads"] == 84 and
          result["rankings"] == [subgroup.compact.rank(case) for case in result["cases"]],
          "Invalid fixed profile coverage or routing")
    return result


def main():
    cli = prior.parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    cli.add_argument("--scene", choices=STAGES)
    args = cli.parse_args()
    check(not os.path.lexists(args.out), "Require a fresh report path")
    if args.worker:
        return worker(args)
    check(args.scene in STAGES and args.resume_from is None and args.stop_after is None,
          "Require a fresh single-scene job")
    phase = STAGES[args.scene]
    matrix = [binding(args.scene)[0]]
    if args.cpu_preflight:
        check("mlx.core" not in sys.modules, "CPU preflight imported MLX")
        write_report(args.out, dict(status="PASS", phase=phase, jobs=matrix, image_reads=0,
                                   source_sha256={name: digest(HERE / name) for name in SOURCES}))
        return 0
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(args.attest_m4 and rc == 0 and cpu.strip() == "Apple M4", "Verified Apple M4 host required")
    with (patch.object(lease, "LEGACY", guard.LEGACY), patch.object(lease, "legacy_pids", guard.campaign_legacy_pids),
          patch.object(prior.admission, "CEILING", prior.GPU_CEILING),
          patch.object(prior.training_lease, "stable_gate", guard.admission)):
        return prior.campaign(args, phase, Path(__file__).name, lambda stage: matrix,
                              lambda rows, stage: summarize(rows, matrix), SOURCES)


if __name__ == "__main__":
    raise SystemExit(main())
