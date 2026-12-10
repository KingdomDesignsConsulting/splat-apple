"""Guarded M4 process-death cases for the corrected prepared training publisher."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import resource
import selectors
import signal
import subprocess
import sys
from time import perf_counter, sleep
from unittest.mock import patch

import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import ROOT, digest, invariants, inventory, metadata, write_report
from run_phase140_143 import label
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase261_integrated import SOURCES
from run_phase297_replay import check
from run_phase334_kitchen_final import DOC, GPU_CEILING, shared_admission
from run_phase337_prepared_process_restart import child, prior, read
from run_phase343_keyfix_training import EXTRA_SOURCES
from run_phase345_corrected_streams import DESCRIPTORS, MODULE, inputs
from phase291_320.phase348_publication_faults import install_hooks, inventory as public_inventory

from mlx_gs.training import practical_checkpoint as codec
from mlx_gs.training.keyfix_identity import checkpoint_identity


STAGE = "348"
CONTRACT = "phase291_320/PHASE348_PUBLICATION_FAULT_CONTRACT.md"
SOURCE_PINS = {
    "prepared_train.py": "c18ea09f907cd3c4217b67a7753c95591e8d793c2030322587f8c3b6c27dfca5",
    "prepared_train_streamed.py": "2625fa6b61562a924286e9618aa4682bf941ff6f50c156da128fd8c441d47236",
    "preview_checkpoint.py": "dc782aa3c306fba060597f50475649914d3eea61ccdce2ff6712ba87a0996c32",
    "training/deterministic_shape_keyfix.py": "b942cade1fc892b457fc89207cb417cc775086f3dc0cde291fd70f0c61ca9f46",
    "training/keyfix_identity.py": "7e033891176dcab142c71032be623a5da7a6263b4c2d2a57c2f39b67f5803ad0",
    "training/bounded_tiles_keyfix.py": "29d822554ad77d976fac69d6976c205343a2f79d671ab344246fcbef2e2a9131",
    "training/practical_checkpoint.py": "d9c004fafbfb6eec6adc06b41e6c732d79946e035fce209531dae5d53c3d012d",
}
PHASE345_SHA = "ec96225b2c22c04446c34bac7429471da9d67db728aea8bf5fb100fe44e531bf"
STEP119 = "bfa5f39475c0f0f8a66dbf19974ed28f62d9a047e1b2c73edc54c5d3136c27a4"
STEP121 = "25ed362782bf1c4bb3a500ac5eaa519882ae5408c7f4f0ac05c137cee65521bc"
MODES = ("control", "before-marker", "after-marker", "recovery")
EXPECTED = ("model.splat", "preview.json", "receipt.json")
IDENTITY = checkpoint_identity(DESCRIPTORS["kitchen"])


def source_check():
    check(all(digest(ROOT / "mlx_gs" / path) == expected for path, expected in SOURCE_PINS.items()),
          "Phase 345 production source differs")


def phase345():
    source_check()
    path = Path(os.environ["PHASE348_PHASE345_REPORT"]).resolve(strict=True)
    check(digest(path) == PHASE345_SHA, "Unexpected Phase 345 supervisor report")
    report = read(path)
    check(report["status"] == "PASS" and report["phase"] == "345", "Phase 345 did not complete")
    artifacts = path.with_name(path.stem + "_artifacts")
    archive = [artifacts / f"real_kitchen_4096x640x480_{i}_{name}.private"
               for i, name in ((1, "before-edit"), (0, "reference"))]
    snapshots = [train_inventory(folder, set(EXPECTED)) for folder in archive]
    check(snapshots[0]["model.splat"] == STEP119 and snapshots[1]["model.splat"] == STEP121,
          "Phase 345 checkpoints changed")
    for folder, snapshot, step in zip(archive, snapshots, (119, 121), strict=True):
        receipt, header = binding(folder, snapshot)
        check(receipt["step"] == header["steps"] == step and receipt["prepared_sha256"] ==
              inputs("kitchen")[2]["prepared_sha256"], "Phase 345 training provenance differs")
        row = next(x for x in report["matrix"]["rows"] if x["checkpoint_sha256"] == snapshot["model.splat"])
        check(row["receipt_sha256"] == snapshot["receipt.json"], "Phase 345 receipt differs")
    return archive, snapshots


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15, "Unexpected Phase 348 stage or GPU policy")
    _, _, spec = inputs("kitchen")
    return [dict(stage=stage, kind="real", workload="corrected-publication-fault", density="4096x640x480",
                 block=block, mode=mode, seed=spec["seed"], gpu_ceiling=GPU_CEILING,
                 descriptor_sha256=DESCRIPTORS["kitchen"], prepared_sha256=spec["prepared_sha256"],
                 phase345_sha256=PHASE345_SHA) for block, mode in enumerate(MODES)]


def argv(source, sha):
    descriptor, storage, _ = inputs("kitchen")
    return ["--descriptor", str(descriptor), "--descriptor-sha256", DESCRIPTORS["kitchen"],
            "--prepared", str(storage), "--resume", str(source), "--resume-sha256", sha]


def train_inventory(out, names):
    value = public_inventory(out)
    check(value is not None and set(value) == names, "Unexpected public output set")
    return value


def binding(out, snapshot):
    receipt = read(out / "receipt.json")
    header, arrays = codec.load(out / "model.splat", IDENTITY)
    camera = read(out / "preview.json")
    check(receipt["status"] == "PASS" and receipt["version"] == 3 and
          receipt["identity"] == header["identity"] == camera["identity"] == IDENTITY and
          receipt["training_descriptor_sha256"] == DESCRIPTORS["kitchen"] and
          receipt["step"] == header["steps"] and receipt["population"] == header["population"] and
          receipt["checkpoint_sha256"] == camera["checkpoint_sha256"] == snapshot["model.splat"] and
          receipt["preview_descriptor_sha256"] == snapshot["preview.json"] and
          camera["renderer"] == "bounded-sh0-keyfix-v2" and
          camera["camera"]["id"] == receipt["preview_camera_id"] == "train-0090" and len(arrays) == 19,
          "Public receipt, preview descriptor or checkpoint binding differs")
    return receipt, header


def fault_entry(mode, out, train_args):
    """Fault injection stays in the child; the actual public CLI does the update."""
    require_inherited_lease()
    source_check()
    from mlx_gs import prepared_train_streamed

    with ExitStack() as stack:
        install_hooks(stack, mode, out)
        return prepared_train_streamed.main(train_args)


def fault_child(directory, name, fd, mode, out, train_args):
    stdout_path = directory / f"{name}.stdout.log"
    stderr_path = directory / f"{name}.stderr.log"
    environment = dict(os.environ, SPLAT_LEASE_FD=str(fd), SPLAT_LEASE_PID=str(os.getpid()))
    command = [sys.executable, "-E", str(Path(__file__).resolve()),
               "--fault-child", mode, str(out), *train_args]
    check(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss == 0, "Fault worker already ran a child")
    start = perf_counter()
    with stderr_path.open("xb") as stderr, subprocess.Popen(command, cwd=ROOT, env=environment,
            pass_fds=(fd,), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr) as process:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                if not selector.select(120):
                    raise TimeoutError(f"Fault child never reached {mode}")
                output = os.read(process.stdout.fileno(), 4096)
            with stdout_path.open("xb") as stdout:
                stdout.write(output)
            check(output == mode.encode("ascii") + b"\n" and process.poll() is None,
                  "Fault child did not synchronize exactly at its planned marker")
            # Popen refers only to the child this worker just created. Never signal a discovered PID.
            process.kill()
            tail, _ = process.communicate(timeout=10)
            check(process.returncode == -signal.SIGKILL and tail == b"", "Unexpected fault process exit")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    check(require_inherited_lease() == fd and rss > 0, "Fault worker lost its lease or native RSS")
    return dict(module=MODULE, wall_seconds=perf_counter()-start, rss_bytes=rss, worker_pid=os.getpid(),
                cli_pid=process.pid, lease_inherited=True, returncode=process.returncode, stop_point=mode,
                stdout_sha256=digest(stdout_path), stderr_sha256=digest(stderr_path))


def cpu_command(base, options, directory, name, expected):
    result = subprocess.run([sys.executable, "-E", "-m", MODULE, *base, *options], cwd=ROOT,
                            capture_output=True, timeout=90)
    stdout, stderr = directory / f"{name}.stdout.log", directory / f"{name}.stderr.log"
    with stdout.open("xb") as file:
        file.write(result.stdout)
    with stderr.open("xb") as file:
        file.write(result.stderr)
    if expected:
        check(result.returncode == 1 and expected.encode() in result.stderr and not result.stdout,
              "Public CLI did not reject the expected fault state")
        receipt = None
    else:
        check(result.returncode == 0 and not result.stderr, "Public CPU validation failed")
        receipt = json.loads(result.stdout)
    return receipt, dict(exit_code=result.returncode, stdout_sha256=digest(stdout), stderr_sha256=digest(stderr))


def training_receipt(path, snapshot, *, start, sha, edit):
    receipt, header = binding(path, snapshot)
    _, _, spec = inputs("kitchen")
    check(receipt["start_step"] == start and receipt["step"] == start + 1 and receipt["resume_sha256"] == sha and
          receipt["view_indices"] == spec["sampler_order"][start:start+1] and receipt["events"] == edit and
          header["runtime"]["edits"] == receipt["edits"] == 1 and
          receipt["target_validation"] == "consumed_views", "Fault run departed from the frozen sampler or edit")
    return receipt


def execute(directory, job, fd):
    archives, archive_snapshots = phase345()
    original119, reference121 = archives
    edit = read(reference121 / "receipt.json")["events"]
    mode = job["mode"]
    name = label(job)
    out = directory / f"{name}.private"
    base = argv(original119 / "model.splat", STEP119)
    train_args = [*base, "--steps", "1", "--out", str(out), "--preview-camera", "train-0090"]
    extra = {}
    if mode == "control":
        run = child(directory, name, fd, MODULE, train_args)
        snapshot = train_inventory(out, set(EXPECTED))
        receipt = training_receipt(out, snapshot, start=119, sha=STEP119, edit=edit)
    elif mode in MODES[1:3]:
        control_path, control = prior(directory, jobs(STAGE)[0])
        run = fault_child(directory, name, fd, mode, out, train_args)
        names = set(EXPECTED[:2] if mode == "before-marker" else EXPECTED)
        snapshot = train_inventory(out, names)
        check(all(snapshot[key] == control["public_sha256"][key] for key in EXPECTED[:2]),
              "Fault did not retain the same model and preview as the control")
        receipt = training_receipt(out, snapshot, start=119, sha=STEP119, edit=edit) if mode == "after-marker" else None
        if receipt is not None:
            normal = read(control_path / "receipt.json")
            check({k:v for k,v in receipt.items() if k != "training_seconds"} ==
                  {k:v for k,v in normal.items() if k != "training_seconds"},
                  "Committed fault receipt differs from nonfaulted run")
        _, extra["same_path_retry"] = cpu_command(base, ["--steps", "1", "--out", str(out)], directory,
                                                  name + "-retry", "Output path already exists")
        check(train_inventory(out, names) == snapshot, "Same-path retry changed fault evidence")
        if mode == "after-marker":
            fault_model = out / "model.splat"
            fault_sha = snapshot["model.splat"]
            _, extra["wrong_hash_rejected"] = cpu_command(argv(fault_model, "0"*64), ["--validate-only"],
                                                          directory, name + "-wrong-hash", "SHA-256")
            validation, extra["validation_io"] = cpu_command(argv(fault_model, fault_sha), ["--validate-only"],
                                                              directory, name + "-validate", None)
            check(validation["status"] == "PASS" and validation["start_step"] == 120 and
                  validation["identity"] == IDENTITY and validation["resume_sha256"] == fault_sha and
                  validation["training_views"] == 255 and validation["target_validation"] == "all_views",
                  "Public CPU validation did not reauthenticate the committed step-120 checkpoint")
            extra["validated_training_views"] = validation["training_views"]
            check(train_inventory(out, names) == snapshot, "Validation changed committed fault evidence")
    else:
        fault_path, committed = prior(directory, jobs(STAGE)[2])
        incomplete = directory / f"{label(jobs(STAGE)[1])}.private"
        before = train_inventory(incomplete, set(EXPECTED[:2]))
        fault_model = fault_path / "model.splat"
        fault_sha = committed["checkpoint_sha256"]
        check(committed["validated_training_views"] == 255 and committed["wrong_hash_rejected"]["exit_code"] == 1,
              "Committed fault output was not independently accepted by the CPU CLI")
        resume = argv(fault_model, fault_sha)
        run = child(directory, name, fd, MODULE, [*resume, "--steps", "1", "--out", str(out),
                                                  "--preview-camera", "train-0090"])
        snapshot = train_inventory(out, set(EXPECTED))
        receipt = training_receipt(out, snapshot, start=120, sha=fault_sha, edit=[])
        original = read(reference121 / "receipt.json")
        check(snapshot["model.splat"] == STEP121 and snapshot["preview.json"] == original["preview_descriptor_sha256"] and
              all(receipt[key] == original[key] for key in ("step", "population", "preview_frame_sha256", "last_loss")) and
              receipt["view_indices"] == original["view_indices"][-1:],
              "Recovered checkpoint, preview or step-121 loss/view differs from uninterrupted Phase 345")
        check(train_inventory(fault_path, set(EXPECTED)) == committed["public_sha256"] and
              train_inventory(incomplete, set(EXPECTED[:2])) == before, "Recovery changed original fault outputs")
    if mode in ("control", "recovery"):
        check(receipt == read(directory / f"{name}.stdout.json"), "CLI and committed receipt differ")
    check([train_inventory(folder, set(EXPECTED)) for folder in archives] == archive_snapshots,
          "Phase 345 source artifacts changed")
    return dict(**run, **extra, public_sha256=snapshot, checkpoint_sha256=snapshot["model.splat"],
                preview_descriptor_sha256=snapshot["preview.json"], receipt_sha256=snapshot.get("receipt.json"),
                step=None if receipt is None else receipt["step"], receipt_committed=receipt is not None,
                edit=None if receipt is None else receipt["events"],
                preview_frame_sha256=None if receipt is None else receipt["preview_frame_sha256"])


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected Phase 348 job")
    wheels = read(args.out.parent / "wheel_cache_manifest.json")
    check(wheels == read(DOC / "wheels.json") and not wheels["missing"], "Isolated wheels differ")
    try:
        result = execute(args.out.parent, job, fd)
    finally:
        sleep(4)
    checks = {key: result[key] for key in ("checkpoint_sha256", "stdout_sha256", "stderr_sha256")}
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()), result=result,
                               output_checksums=checks))
    return 0


def summarize(rows, stage):
    results = [row["result"] for row in indexed(rows, jobs(stage)).values()]
    check(len({row["worker_pid"] for row in results}) == len({row["cli_pid"] for row in results}) == 4 and
          [row["returncode"] for row in results] == [0, -signal.SIGKILL, -signal.SIGKILL, 0] and
          [row["receipt_committed"] for row in results] == [True, False, True, True] and
          results[-1]["checkpoint_sha256"] == STEP121, "Phase 348 fault/recovery matrix differs")
    return dict(exact_recovery=True, views_authenticated=255, dev_reads=0, final_reads=0, rows=results)


def main():
    if sys.argv[1:2] == ["--fault-child"]:
        entry = argparse.ArgumentParser()
        entry.add_argument("mode", choices=MODES[1:3])
        entry.add_argument("out", type=Path)
        cli, train_args = entry.parse_known_args(sys.argv[2:])
        return fault_entry(cli.mode, cli.out, train_args)
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    archives, _ = phase345()
    if args.cpu_preflight:
        command = [sys.executable, "-E", "-m", MODULE, *argv(archives[0] / "model.splat", STEP119), "--validate-only"]
        result = json.loads(subprocess.run(command, cwd=ROOT, check=True, capture_output=True, timeout=90).stdout)
        check(result["identity"] == IDENTITY and result["start_step"] == 119 and result["training_views"] == 255
              and result["target_validation"] == "all_views", "Phase 348 CPU provenance preflight differs")
        write_report(args.out, dict(status="PASS", validated_views=255, phase345_sha256=PHASE345_SHA,
                                    step119_sha256=STEP119, expected_step121_sha256=STEP121, jobs=jobs(STAGE)))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Fault campaign requires four fresh workers")
    sources = (*SOURCES, *EXTRA_SOURCES, CONTRACT, "phase291_320/phase348_publication_faults.py",
               "phase291_320/phase348_cpu_publication_fault_readback.json", "run_phase337_prepared_process_restart.py",
               "run_phase345_corrected_streams.py", "phase291_320/phase341_streamed_fixture_readback.json",
               "phase291_320/phase342_streamed_benchmark_readback.json",
               *("../../../../mlx_gs/" + path for path in SOURCE_PINS))
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, sources)


if __name__ == "__main__":
    sys.exit(main())
