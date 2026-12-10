"""Qualify the public corrected preview at and just above its interaction cap."""
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np
from PIL import Image

import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import identity as job_identity, indexed
from qualification_common import ROOT, digest, invariants, inventory, metadata, write_report
from run_phase140_143 import label
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase297_replay import check
from run_phase334_kitchen_final import DOC, GPU_CEILING, shared_admission
from run_phase337_prepared_process_restart import child, read

sys.path.insert(0, str(ROOT))
from mlx_gs import preview_checkpoint as preview
from mlx_gs.training import gradient_reference as oracle
from mlx_gs.training import practical_checkpoint as codec

STAGE = "351"
WIDTH, HEIGHT, EDGE = 352, 240, 16
WIDE = 6060
POINTS = WIDE + 1
LIMIT = 2_000_000
EXPECTED_RGB = [55, 127, 199]
MODELS = {
    "at-cap": {"offset": 0, "count": LIMIT},
    "over-cap": {"offset": 16, "count": LIMIT + 20},
}
ERROR = "Preview failed: Actual training tile list exceeds the two-million interaction budget"
CONTRACT = "phase291_320/PHASE351_PREVIEW_CAPACITY_BOUNDARY_CONTRACT.md"
PROOF = "phase351_preview_capacity_cpu_readback.json"
PINS = {
    "mlx_gs/preview_checkpoint.py": "dc782aa3c306fba060597f50475649914d3eea61ccdce2ff6712ba87a0996c32",
    "mlx_gs/training/bounded_tiles_keyfix.py": "29d822554ad77d976fac69d6976c205343a2f79d671ab344246fcbef2e2a9131",
    "mlx_gs/training/bounded_tiles.py": "591df36095b630837500d5e282ee1aca5caf1f83032e34f26a03167d808db459",
}


def parameters(offset):
    arrays = {name: np.zeros(shape, dtype=dtype) for name, (shape, dtype) in codec.layout(POINTS).items()}
    arrays["ids"][:] = np.arange(POINTS)
    arrays["parents"][:] = -1
    means = arrays["parameter_means"]
    means[:, 2] = 1
    means[-1, 1] = (offset - HEIGHT / 2) / 16
    scales = arrays["parameter_scales"]
    scales[:] = [3.5, 3.5, -8]
    scales[-1, :2] = np.log(50 / 16)
    arrays["parameter_quaternions"][:, 0] = 1
    arrays["parameter_opacities"][:, 0] = 12
    arrays["parameter_opacities"][-1, 0] = -32
    arrays["parameter_sh_coeffs"][:WIDE, 0] = [-1, 0, 1]
    return arrays


def geometry(params, camera):
    """Derive exact footprints and bound the maximum compositor work per pixel."""
    values = [params[name].astype(np.float64) for name in codec.FIELDS]
    center, conic, opacity, colors = oracle.project(values, np.eye(4), camera["intrinsics"])
    radii = np.ceil(3 * np.sqrt(np.linalg.eigvalsh(np.linalg.inv(conic))[:, -1])).clip(0, 1000)
    limits = np.array([WIDTH // EDGE - 1, HEIGHT // EDGE - 1])
    lo = np.floor((center - radii[:, None]) / EDGE).astype(int).clip(0, limits)
    hi = np.floor((center + radii[:, None]) / EDGE).astype(int).clip(0, limits)
    slots = hi - lo + 1
    corner = np.array([[0, 0], [WIDTH - 1, 0], [0, HEIGHT - 1], [WIDTH - 1, HEIGHT - 1]]) - center[0]
    exponent = -0.5 * np.einsum("ni,ij,nj->n", corner, conic[0], corner)
    alpha_min = float((-np.expm1(-opacity[0, 0] * np.exp(exponent))).min())
    work_bound = int(np.ceil(np.log(0.0001) / np.log1p(-alpha_min))) + 1
    alpha_max = float(-np.expm1(-opacity[0, 0]))
    min_rgb = (255 * colors[0] * (1 - 0.0001 / (1 - alpha_max))).astype(np.uint8)
    max_rgb = (255 * colors[0]).astype(np.uint8)
    check(np.all(values[0][:, 2] == 1) and np.all(slots[:-1] == [22, 15]) and
          int(radii[-1]) == 151 and work_bound <= 12 and
          min_rgb.tolist() == max_rgb.tolist() == EXPECTED_RGB,
          "Exact geometric footprint or early-stop bound differs")
    return dict(interactions=int(slots.prod(axis=1).sum()), wide_rows=WIDE,
                wide_row_tiles=slots[0].tolist(), final_row_tiles=slots[-1].tolist(),
                final_row_radius_pixels=int(radii[-1]), minimum_broad_alpha=alpha_min,
                conservative_pixel_iterations=work_bound)


def make_fixture(folder, mode):
    folder.mkdir()
    args = MODELS[mode]
    arrays = parameters(args["offset"])
    token = sha256(f"splat-apple/phase351/{mode}".encode()).hexdigest()
    model = folder / "model.splat"
    codec.save(model, token, 1, {"next_id": POINTS}, arrays)
    spec = folder / "preview.json"
    camera = dict(id="synthetic-capacity", role="train", size=[WIDTH, HEIGHT],
                  intrinsics=[16, 16, WIDTH // 2, HEIGHT // 2], w2c=np.eye(4).tolist())
    prepared = sha256(b"".join(arrays["parameter_" + name].tobytes() for name in codec.FIELDS)).hexdigest()
    descriptor = dict(version=2, renderer=preview.KEYFIX_RENDERER, checkpoint_sha256=digest(model),
                      identity=token, camera=camera, provenance=dict(protocol_sha256=token, prepared_sha256=prepared))
    write_report(spec, descriptor)
    opened, header, params = preview.load_preview(spec, digest(spec), model)
    check(opened == descriptor and header["population"] == POINTS and header["steps"] == 1 and
          all(params[name].tobytes() == arrays["parameter_" + name].tobytes() for name in codec.FIELDS),
          "Public preview could not authenticate synthetic parameters")
    proof = geometry(params, camera)
    check(proof["interactions"] == args["count"], "Synthetic camera did not produce its exact capacity witness")
    record = dict(model_sha256=digest(model), descriptor_sha256=digest(spec), population=POINTS, **proof)
    return model, spec, record


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15 and
          all(digest(ROOT / file) == expected for file, expected in PINS.items()),
          "Unexpected capacity boundary stage, renderer source or GPU policy")
    return [dict(stage=stage, kind="contracts", workload="preview-cap", density=f"{POINTS}x{WIDTH}x{HEIGHT}",
                 block=index, mode=mode, seed=351, gpu_ceiling=GPU_CEILING, interactions=item["count"])
            for index, (mode, item) in enumerate(MODELS.items())]


def rejected_child(directory, name, fd, argv, out):
    env = dict(os.environ, SPLAT_LEASE_FD=str(fd), SPLAT_LEASE_PID=str(os.getpid()))
    check(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss == 0, "Worker previously launched a child")
    stdout = directory / f"{name}.stdout.json"
    stderr = directory / f"{name}.stderr.log"
    start = perf_counter()
    with stdout.open("xb") as output, stderr.open("xb") as diagnostic:
        with subprocess.Popen([sys.executable, "-E", "-m", "mlx_gs.preview_checkpoint", *argv],
                              cwd=ROOT, env=env, stdout=output, stderr=diagnostic, pass_fds=(fd,)) as process:
            try:
                code = process.wait(timeout=240)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise
    wall = perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    check(require_inherited_lease() == fd and code == 1 and rss > 0 and wall > 0
          and stdout.read_bytes() == b"" and stderr.read_text().strip() == ERROR
          and not os.path.lexists(out), "Over-cap public preview did not fail at the pre-expansion guard")
    return dict(module="mlx_gs.preview_checkpoint", wall_seconds=wall, rss_bytes=rss,
                worker_pid=os.getpid(), cli_pid=process.pid, lease_inherited=True, returncode=code,
                stdout_sha256=digest(stdout), stderr_sha256=digest(stderr),
                error=ERROR, output_created=False)


def preview_cell(directory, job, fd):
    mode, name = job["mode"], label(job)
    model, descriptor, proof = make_fixture(directory / f"{name}.fixture", mode)
    expected = read(DOC / PROOF)["cases"][mode]
    check(proof == expected and job["interactions"] == proof["interactions"], "Frozen capacity fixture differs")
    out = directory / f"{name}.private"
    argv = ["--descriptor", str(descriptor), "--descriptor-sha256", proof["descriptor_sha256"],
            "--checkpoint", str(model), "--out", str(out)]
    if mode == "over-cap":
        return dict(**rejected_child(directory, name, fd, argv, out), fixture=proof)
    run = child(directory, name, fd, "mlx_gs.preview_checkpoint", argv)
    receipt = read(out / "receipt.json")
    png = out / "preview.png"
    with Image.open(png) as image:
        check(image.mode == "RGB" and image.size == (WIDTH, HEIGHT), "Accepted preview format differs")
        pixels = np.asarray(image)
    check(receipt == read(directory / f"{name}.stdout.json") and receipt["status"] == "PASS"
          and receipt["population"] == POINTS and receipt["step"] == 1
          and receipt["renderer"] == preview.KEYFIX_RENDERER and receipt["size"] == [WIDTH, HEIGHT]
          and receipt["descriptor_sha256"] == proof["descriptor_sha256"]
          and receipt["checkpoint_sha256"] == proof["model_sha256"]
          and receipt["render"]["interactions"] == LIMIT and receipt["png_sha256"] == digest(png)
          and np.all(pixels == EXPECTED_RGB), "At-cap preview did not match its frozen image or receipt")
    return dict(**run, fixture=proof, receipt_sha256=digest(out / "receipt.json"),
                png_sha256=digest(png), decoded_sha256=sha256(pixels.tobytes()).hexdigest(),
                expected_rgb=EXPECTED_RGB, render=receipt["render"])


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected capacity worker")
    wheels = read(args.out.parent / "wheel_cache_manifest.json")
    check(wheels == read(DOC / "wheels.json") and not wheels["missing"], "Isolated dependencies differ")
    try:
        result = preview_cell(args.out.parent, job, fd)
    finally:
        sleep(4)
    checksums = {k: result[k] for k in ("stdout_sha256", "stderr_sha256", "receipt_sha256") if k in result}
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums=checksums))
    return 0


def summarize(rows, stage):
    expected = jobs(stage)
    workers = indexed(rows, expected)
    ordered = {job["mode"]: workers[job_identity(job)]["result"] for job in expected}
    left, right = ordered.values()
    check(len({r[k] for r in ordered.values() for k in ("cli_pid", "worker_pid")}) == 4
          and all(r["lease_inherited"] for r in ordered.values())
          and left["returncode"] == 0 and right["returncode"] == 1
          and right["output_created"] is False, "Physical capacity acceptance and refusal differ")
    return dict(rows=ordered, fresh_cli_children=2, dataset_reads=0)


def main():
    cli = parser()
    cli.add_argument("--cpu-preflight", type=Path, metavar="NEW_DIRECTORY")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight is not None:
        jobs(STAGE)
        fixture = args.cpu_preflight
        fixture.mkdir()
        cases = {mode: make_fixture(fixture / mode, mode)[2] for mode in MODELS}
        write_report(args.out, dict(status="PASS", phase=int(STAGE), cases=cases, size=[WIDTH, HEIGHT],
                                   expected_rgb=EXPECTED_RGB, dataset_reads=0))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Capacity matrix must run fresh and complete")
    with patch.object(admission, "CEILING", GPU_CEILING), patch.object(training_lease, "stable_gate", shared_admission):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, (
            CONTRACT, f"phase291_320/{PROOF}", "phase291_320/wheels.json",
            "run_phase297_replay.py", "run_phase334_kitchen_final.py", "run_phase337_prepared_process_restart.py",
            *(f"../../../../{path}" for path in PINS),
            "../../../../mlx_gs/training/gradient_reference.py", "../../../../mlx_gs/training/practical_checkpoint.py",
            "../../../../mlx_gs/training/differentiable.py", "../../../../mlx_gs/renderer/projection.py",
            "../../../../mlx_gs/renderer/renderer.py", "../../../../mlx_gs/renderer/projected_metal.py",
            "../../../../mlx_gs/core/gaussians.py"))


if __name__ == "__main__":
    sys.exit(main())
