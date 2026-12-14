"""Serve a single authenticated installed frame to the macOS preview app."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

from PIL import Image

import phase140_gpu_lease as lease
import phase412_gpu_admission as guard
import run_phase437_renderer_series as series
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase297_replay import check

STAGE = "485"
P436 = "phase436-controls-20261214-093201.json"
PIN = "9c7998699fcd350d8c6e776972a79120cd3e08ceefcf5c39d078d8006f3ea0b8"
control, installed, prior = series.control, series.installed, series.prior
coverage = control.coverage
SOURCES = (Path(__file__).name, *series.SOURCES)


def selection(root, scene, index):
    controls = control.controls(root)
    series.chain(controls, [(PIN, root / P436)])
    slot = control.ALL.index((scene, index))
    descriptor = controls[1][slot]
    checkpoint, spec = controls[2][slot]
    check(spec["scene"] == scene and spec["phase394_case"] == f"case-{index}" and
          descriptor["camera"]["role"] == "train" and prior.GPU_CEILING == 15, "Invalid preview selection")
    job = dict(stage=STAGE, kind="real", workload="mac-preview", density=scene, mode=f"case-{index}",
               block=0, scene=scene, case=index, seed=coverage.SCENES[scene]["seed"], gpu_ceiling=15,
               controls_sha256=PIN, spec=spec,
               wheel_sha256=control.compact.WHEEL, observer_sha256=digest(HERE / installed.OBSERVER_SOURCE))
    return job, descriptor, checkpoint


def validate(job, receipt, out):
    spec = job["spec"]
    scene = job["scene"]
    step = coverage.SCENES[scene]["step"]
    png = out / "preview.png"
    with Image.open(png, formats=("PNG",)) as image:
        check(image.mode == "RGB" and list(image.size) == spec["size"], "Unexpected preview raster")
        decoded = sha256(image.tobytes()).hexdigest()
    expected = spec["signature"]
    render = receipt["render"]
    check(receipt == prior.read(out / "receipt.json") and receipt["status"] == "PASS" and
          receipt["mode"] == "preview" and receipt["role"] == "train" and
          receipt["renderer"] == coverage.preview.KEYFIX_RENDERER and receipt["population"] == 4096 and
          receipt["step"] == step and receipt["camera_id"] == spec["camera"] and
          all(receipt[k] == spec[k] for k in ("size", "descriptor_sha256", "checkpoint_sha256")) and
          digest(png) == receipt["png_sha256"] == expected["png_sha256"], "Installed preview evidence differs")
    control.resource(dict(render, frame_sha256=receipt["frame_sha256"], decoded_sha256=decoded), expected)
    return dict(scene=scene, case=job["case"], camera=spec["camera"], size=spec["size"], step=step,
                png="preview.png", descriptor_sha256=spec["descriptor_sha256"],
                checkpoint_sha256=spec["checkpoint_sha256"], device=render["device"],
                render_seconds=render["seconds"], **expected)


def worker(args):
    fd = lease.require_inherited_lease()
    job = json.loads(args.worker)
    directory, name = args.out.parent, prior.label(job)
    try:
        expected, descriptor, checkpoint = selection(Path(os.environ["PHASE400_RESULTS"]), job["scene"], job["case"])
        wheels = prior.read(directory / "wheel_cache_manifest.json")
        check(job == expected and wheels == prior.read(HERE / coverage.WHEELS) and not wheels["missing"],
              "Preview inputs or dependencies differ")
        path, out = directory / "camera.json", directory / (name + ".private")
        with path.open("xb") as stream:
            stream.write(coverage.canonical(descriptor))
        argv = ["--descriptor", path, "--descriptor-sha256", job["spec"]["descriptor_sha256"],
                "--checkpoint", checkpoint, "--out", out]
        with patch.object(installed.installed_v4, "package", control.compact.package):
            process, receipt = installed.observed_launch(directory, name, fd, job, "preview", argv,
                                                         installed.installed_v4.PREVIEW_REQUIRED)
        frame = validate(job, receipt, out)
        check(lease.require_inherited_lease() == fd and guard.host_guard()["free_memory_pct"] >= 20,
              "Post-render lease or host check failed")
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                 dependency_inventory_sha=prior.hash_inventory(inventory()), result=dict(process=process, frame=frame),
                 output_checksums={k: process[k] for k in ("stdout_sha256", "stderr_sha256", "origin_sha256")}))
    return 0


def native(args, job, target):
    def summary(rows, stage):
        row, = prior.indexed(rows, [job]).values()
        check(stage == STAGE and row["job"] == job and row["result"]["process"]["lease_inherited"],
              "Unexpected preview worker")
        return row["result"]["frame"]

    args.out = target.parent / "supervisor.json"
    with (control.compact.installed_environment(), patch.object(lease, "LEGACY", guard.LEGACY),
          patch.object(lease, "legacy_pids", guard.campaign_legacy_pids),
          patch.object(prior.admission, "CEILING", 15), patch.object(prior.training_lease, "stable_gate", guard.admission)):
        rc = prior.campaign(args, STAGE, Path(__file__).name, lambda stage: [job], summary, SOURCES)
    report = prior.read(args.out)
    closed = [entry["event"] for entry in report["lock_events"]] == ["acquired", "owner_closed"]
    response = dict(status=report["status"], phase=STAGE, owner_closed=closed, supervisor_sha256=digest(args.out))
    if rc:
        write_report(target, dict(response, error=report.get("error", "Preview unavailable")))
        return rc
    check(closed and report["status"] == "PASS" and report["executed_verified"] == 1 and report["reused"] == 0,
          "Missing fresh preview or lease closure")
    folder = Path(report["artifacts"]) / (prior.label(job) + ".private")
    matrix = validate(job, prior.read(folder / "receipt.json"), folder)
    check(matrix == report["matrix"], "Post-render identity changed")
    data = coverage.preview.read_verified(folder / "preview.png", matrix["png_sha256"], 8 * 2**20)
    with (target.parent / "preview.png").open("xb") as stream:
        stream.write(data)
    write_report(target, dict(response, matrix=matrix))
    return 0


def main():
    os.umask(0o077)
    cli = prior.parser()
    cli.add_argument("--scene", choices=("room", "kitchen"))
    cli.add_argument("--case", type=int, choices=range(4))
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    target = args.out.absolute()
    check(args.scene and args.case is not None and args.cpu_preflight != args.attest_m4 and
          args.resume_from is None and args.stop_after is None and not os.path.lexists(target),
          "Require fresh output, one scene and case, and exactly one execution mode")
    if not args.cpu_preflight:
        check(target.parent.stat().st_mode & 0o077 == 0 and target.name not in ("preview.png", "supervisor.json")
              and not any(os.path.lexists(target.parent / n) for n in
                          ("preview.png", "supervisor.json", "supervisor_artifacts")), "Require fresh private folder")
    with control.environment() as root:
        job = selection(root, args.scene, args.case)[0]
        check("mlx.core" not in sys.modules, "Unexpected MLX import in supervisor")
        if args.cpu_preflight:
            write_report(target, dict(status="PASS", phase=STAGE, jobs=[job], cpu_preflight=True,
                                      source_sha256={name: digest(HERE / name) for name in SOURCES}))
            return 0
        rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
        check(rc == 0 and cpu.strip() == "Apple M4", "Require Apple M4")
        return native(args, job, target)


if __name__ == "__main__":
    raise SystemExit(main())
