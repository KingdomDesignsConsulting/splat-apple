"""Phase 407 Kitchen and 408 Room fixed-state subgroup attribution."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
from time import sleep
from unittest.mock import patch

import phase140_gpu_lease as lease
import phase398_compact_loss_profile as compact
import run_phase398_compact_loss_profile as prior
from phase291_320 import phase401_raster_subgroup_liveness as tiles
from phase291_320.phase405_installed_tile_probe import host_guard as resource_guard
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase297_replay import check, resource

STAGES = {"kitchen": "407", "room": "408"}
CONTRACT = "phase291_320/PHASE407_408_SUBGROUP_PROFILE_CONTRACT.md"
SOURCES = tuple(dict.fromkeys((Path(__file__).name, CONTRACT, "phase291_320/phase405_installed_tile_probe.py",
                             "run_phase398_compact_loss_profile.py", *prior.SOURCES, *tiles.SOURCES)))
ARCHIVES = {
    "kitchen": (("phase398-kitchen-20261211-223753.json", "9507851baa4b003ead7a65cfc522c37ec98e0a6cc173952e4e311c601d5fd2f6"),
                ("phase401-kitchen-20261211-225238.json", "8acf1ed239cb376ca07d32ae3e9dcd8a5cc3d9afc9b5fb5797742ae717b8412f")),
    "room": (("phase398-room-20261211-223851.json", "f1eaaf60f8aaeac2b9f3bf1996b0e09c288ce05b0a4f28dd79d3596e14a96504"),
             ("phase402-room-20261211-225704.json", "db7053c86355b8d95e3790930cce8d8018a80eebb2926a58576f3c6a5fa6bfc5")),
}
LEGACY = re.compile(r"(?:^profile_tilelist\.py$|" + lease.LEGACY.pattern + ")")
profile = compact.profile
original_legacy_pids = lease.legacy_pids


def campaign_legacy_pids(table, current):
    """Recognize relative and absolute Triangle test commands even with unquoted spaces."""
    found = set(original_legacy_pids(table, current))
    for line in table.splitlines():
        fields = line.split(maxsplit=2)
        if len(fields) != 3 or not fields[0].isdigit() or int(fields[0]) == current:
            continue
        command_line = fields[2]
        executable = command_line.split(maxsplit=1)[0].strip("'\"")
        if ("/envs/triangle_splatting/bin/python" in executable and
                ("Testing/" in command_line or "profile_tilelist.py" in command_line)):
            found.add(int(fields[0]))
    return sorted(found)


def host_guard():
    """Check for new non-cooperating workers outside update clocks."""
    rc, table, _ = command(["ps", "-axo", "pid=,ppid=,command="], timeout=10)
    if rc or not table.strip():
        raise lease.AdmissionBusy("Process inventory unavailable")
    with patch.object(lease, "LEGACY", LEGACY):
        running = campaign_legacy_pids(table, os.getpid())
    if running:
        raise lease.AdmissionBusy(f"Concurrent project workers: {running}")
    return dict(resource_guard(), legacy_workers=[])


def archive(scene, index):
    name, sha = ARCHIVES[scene][index]
    path = Path(os.environ["PHASE384_P383_REPORT"]).resolve(strict=True).parent / name
    with patch.dict(os.environ, PHASE407_CONTROL=str(path)):
        report, directory = compact.recovery.archived_supervisor("PHASE407_CONTROL", sha, name[5:8], 1)
    worker, = compact.recovery.authenticated_workers(report, directory, lambda job: job["scene"] == scene)
    check(report["matrix"] == worker["result"]["result"] and report["matrix"]["exact_gate"] and
          report["lock_events"][-1]["event"] == "owner_closed" and
          all(digest(HERE / key) == value for key, value in report["manifest"]["scripts"].items()),
          "Retained profile source, admission or matrix changed")
    return worker["result"]["job"], report["matrix"], directory


def binding(scene):
    _, original = compact.binding(scene)
    proof = tiles.cpu_preflight()
    old_job, old, folder = archive(scene, 0)
    paired_job, paired, paired_folder = archive(scene, 1)
    check(old_job == original and paired["cost_gate"] and paired["disposition"] == "PASS" and
          paired_job["tile_source_sha256"] == proof["candidate_tile_sha256"] and
          all(old_job[key] == paired_job[key] for key in
              ("scene", "seed", "density", "slots", "cameras", "descriptor_sha256", "prepared_sha256")) and
          (profile.WARM, profile.FULL_SAMPLES, profile.DIAGNOSTIC_SAMPLES) == (2, 12, 5),
          "Historical paired evidence differs from the requested compact profile")
    for a, b in zip(old["cases"], paired["cases"], strict=True):
        case = a["case"]
        fingerprint = original["checkpoint_sha256"][case]
        timing = b["timing"]
        pairs = timing["measured_pairs"]
        ratios = [row["observations"]["candidate"]["elapsed_ns"] /
                  row["observations"]["baseline"]["elapsed_ns"] for row in pairs]
        check(a["camera"] == b["camera"] and case == b["case"] and b["exact"] and
              a["detached_loss_cotangent_exact"] and a["checkpoint_sha256"] == fingerprint and
              all(b["signatures"][route] == a["output_signatures"] and
                  b["checkpoint_sha256"][route] == fingerprint ==
                  digest(paired_folder / f"{scene}-liveness.private/{case}-{route}.splat")
                  for route in ("baseline", "candidate")) and
              all(digest(folder / f"profile-{scene}.private/{case}-{suffix}.splat") == fingerprint
                  for suffix in ("full", "instrumented")) and
              timing["exact"] and timing["cost_gate"] and len(pairs) == 12 and
              ratios == timing["paired_ratios"] and median(ratios) == timing["median_paired_ratio"] <= .98,
              "Retained gradients, checkpoints or paired timing evidence differs")
    job = dict(original, stage=STAGES[scene], workload="subgroup-profile",
               compact_report_sha256=ARCHIVES[scene][0][1], paired_report_sha256=ARCHIVES[scene][1][1],
               tile_source_sha256=proof["candidate_tile_sha256"], header_sha256=proof["exact_header_sha256"])
    return job, original, old, paired


def execute(mx, job, directory):
    from mlx_gs.training import deterministic_shape as shape, deterministic_shape_keyfix as keyfix

    expected, original, old, paired = binding(job["scene"])
    check(job == expected and keyfix._backward is shape._backward and shape._backward.__globals__ is vars(shape),
          "Unexpected profile inputs or backward implementation")
    factory = shape.backward_kernels
    stock = factory()
    modified = tiles.candidate_kernels(stock)
    check(modified[0] is stock[0] and modified[2] is stock[2] and modified[1] is not stock[1],
          "Unexpected tile substitution")
    reads = calls = 0
    samples = []
    memory = profile.memory

    def kernels():
        nonlocal calls
        calls += 1
        return modified

    def guarded_memory(device):
        nonlocal reads
        # Phase 384 reads the allocator exactly twice per update, outside its clock.
        if reads % 14 == 0 or reads in (41, 83):
            samples.append(dict(allocator_read=reads, **host_guard()))
        if reads % 2:
            check(calls == (reads + 1) // 2, "Expected one subgroup kernel provision per backward")
        reads += 1
        return memory(device)

    with patch.object(shape, "backward_kernels", kernels), patch.object(profile, "memory", guarded_memory):
        result = compact.execute(mx, original, directory)
    check(shape.backward_kernels is factory and reads == 84 and calls == 42 and
          mx.set_cache_limit(6 * 2**30) == 6 * 2**30, "Unexpected update count, cache or kernel restoration")
    context = []
    for current, previous, pair in zip(result["cases"], old["cases"], paired["cases"], strict=True):
        check(all(current[k] == previous[k] for k in ("case", "camera", "output_signatures", "checkpoint_sha256")),
              "Profile differs from the authenticated compact reference")
        context.append(dict(case=current["case"], compact_full_ms=previous["full_step"]["median_ms"],
                            compact_stages_ms={k: v["median_ms"] for k, v in previous["diagnostic_stages"].items()},
                            subgroup_full_ms=current["full_step"]["median_ms"],
                            paired_median_ratio=pair["timing"]["median_paired_ratio"],
                            paired_full_ms={k: v["median_ms"] for k, v in pair["timing"]["route_time"].items()}))
    return dict(result, historical_context=context, kernel_factory_calls=calls, host_samples=samples,
                tile_source_sha256=job["tile_source_sha256"], header_sha256=job["header_sha256"],
                comparison_scope="Archived timing context only. Current measurements are unpaired.")


def worker(args):
    fd = lease.require_inherited_lease()
    job = json.loads(args.worker)
    try:
        check(job == binding(job["scene"])[0], "Unexpected subgroup profile worker")
        wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
        check(wheels == json.loads((HERE / prior.WHEELS).read_bytes()) and not wheels["missing"],
              "Native profile dependencies differ")
        import mlx.core as mx

        mx.set_cache_limit(6 * 2**30)
        before = resource(mx)
        with mx.stream(mx.gpu):
            result = execute(mx, job, args.out.parent)
        result["worker_resources"] = [before, resource(mx)]
        check(lease.require_inherited_lease() == fd, "Profile worker lost its lease")
    finally:
        sleep(4)
    checksum = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=prior.hash_inventory(inventory()), result=result,
                               output_checksums={"result": checksum}))
    return 0


def admission(report, **options):
    gate = prior.shared_admission(report, **options)
    gate["host"] = host_guard()
    return gate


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
    with patch.object(lease, "LEGACY", LEGACY):
        python = "/opt/envs/triangle_splatting/bin/python"
        table = "\n".join((
            f"1234 1 {python} profile_tilelist.py",
            f"1235 1 {python} -B Testing/run.py",
            f"1236 1 {python} -B /Main Drive/triangle-splatting/Testing/TS-T312/run_runtime.py",
            f'1237 1 {python} -B "/Main Drive/Testing/Other test/unknown.py"',
            f"1238 1 {python} -V",
            "1239 1 /another/bin/python Testing/other.py",
            "1240 1 /another/bin/python run_phase405_installed_subgroup_tiles.py",
            f"1241 1 /bin/zsh -c {python} -B Testing/run.py",
            "9999 1 /other/bin/python run_phase407_subgroup_profile.py --worker",

        ))
        check(campaign_legacy_pids(table, 9999) == [1234, 1235, 1236, 1237, 1240],
              "Triangle or prior campaign worker classification differs")
    if args.cpu_preflight:
        write_report(args.out, dict(status="PASS", phase=phase, jobs=matrix, image_reads=0,
                                   triangle_profiler_rejected=True, triangle_testing_rejected=True,
                                   source_sha256={name: digest(HERE / name) for name in SOURCES}))
        return 0
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(args.attest_m4 and rc == 0 and cpu.strip() == "Apple M4", "Verified Apple M4 host required")

    def summarize(rows, stage):
        check(stage == phase, "Unexpected profile phase")
        result, = prior.indexed(rows, matrix).values()
        return result["result"]

    with (patch.object(lease, "LEGACY", LEGACY), patch.object(lease, "legacy_pids", campaign_legacy_pids),
          patch.object(prior.admission, "CEILING", prior.GPU_CEILING),
          patch.object(prior.training_lease, "stable_gate", admission)):
        return prior.campaign(args, phase, Path(__file__).name, lambda stage: matrix, summarize, SOURCES)


if __name__ == "__main__":
    raise SystemExit(main())
