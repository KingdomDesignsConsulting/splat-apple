"""Verify that an over-budget directional training step publishes no output."""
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

import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, ROOT, digest, invariants, inventory, metadata, write_report
from run_phase140_143 import label
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase297_replay import check
from run_phase334_kitchen_final import GPU_CEILING, shared_admission

sys.path.insert(0, str(ROOT))
from mlx_gs.prepared_train_streamed import FORMAT, open_prepared
from mlx_gs.training.directional_identity import BACKEND, checkpoint_identity
from mlx_gs.training.directional_mean import _selected_worklist
from mlx_gs.training.gradient_reference import project


STAGE, EDGE, POINTS, LIMIT = "378", 16, 1415, 2_000_000
VIEW = "synthetic-directional-visits"
MODULE = "mlx_gs.prepared_train_streamed"
ERROR = "Directional mean replay needs 2,002,225 tile visits, above the 2,000,000 budget"
STDERR = "Streamed prepared training failed: " + ERROR
CONTRACT = "phase291_320/PHASE378_DIRECTIONAL_VISIT_BOUNDARY_CONTRACT.md"
PROOF = "phase291_320/phase378_directional_visit_cpu_readback.json"
PINS = {
    "mlx_gs/training/directional_mean.py": "d3e443afb98b6f630ec1416ba0b8cbe95ccf67740fc0bb259c5890ae64ff817b",
    "mlx_gs/training/deterministic_shape_keyfix.py": "f7e5efa839d321cc8c3ae2bad39e034f1a23caf83b8a08a58e3c211920ba6e5d",
    "mlx_gs/training/bounded_tiles.py": "591df36095b630837500d5e282ee1aca5caf1f83032e34f26a03167d808db459",
    "mlx_gs/prepared_train_streamed.py": "764740f56fa48fbcb9378bc41d7629b4896692e1968d402b097f787d628674c7",
}
FIELDS = ("means", "scales", "quaternions", "opacities", "sh_coeffs")
SHAPE = (16, 16, 3)


def worklist_control():
    positive = POINTS - 1
    positive_ids = np.arange(positive, dtype=np.int32)
    work, order, offsets, visits = _selected_worklist(
        positive_ids, np.array([0, positive], dtype=np.int32), np.ones(positive, dtype=bool), LIMIT)
    check(visits == positive**2 == 1_999_396 and work.shape == (positive, 2) and
          np.all(work[:, 0] == 0) and np.array_equal(work[:, 1], positive_ids) and
          np.array_equal(order, positive_ids) and np.array_equal(offsets, np.arange(positive + 1)),
          "Unexpected permissible one-tile worklist or stable member order")
    try:
        _selected_worklist(np.arange(POINTS, dtype=np.int32), np.array([0, POINTS], dtype=np.int32),
                           np.ones(POINTS, dtype=bool), LIMIT)
    except MemoryError as error:
        check(str(error) == ERROR, "CPU visit bound failed for a different reason")
    else:
        raise ValueError("Over-budget CPU worklist was accepted")
    return dict(admitted_members=positive, admitted_replay_visits=visits, refused_members=POINTS,
                refused_replay_visits=POINTS**2, error=ERROR)


def geometry():
    means = np.zeros((POINTS, 3), dtype="<f4")
    means[:, 2] = 1 / 64
    scales = np.tile(np.log(np.array([1/4, 1/4096, 1/32], dtype=np.float32)), (POINTS, 1)).astype("<f4")
    quat = np.zeros((POINTS, 4), dtype="<f4")
    quat[:, 0] = 1
    params = dict(means=means, scales=scales, quaternions=quat,
                  opacities=np.full((POINTS, 1), -.5, dtype="<f4"),
                  sh_coeffs=np.tile(np.array([[[.1, -.2, .3]]], dtype="<f4"), (POINTS, 1, 1)))
    return dict(**params, W2C=np.eye(4, dtype="<f4")[None, :, :],
                intrinsics=np.array([[16, 16, 8, 8]], dtype="<f8"))


def predict(arrays):
    values = tuple(arrays[field] for field in FIELDS)
    check(all(np.all(array == array[0:1]) for array in values) and np.all(arrays["W2C"][0] == np.eye(4)),
          "Synthetic projector inputs differ")
    depth = values[0][0, 2]
    fx, fy, cx, cy = arrays["intrinsics"][0]
    check(.01 < depth <= .02 and (fx, fy, cx, cy) == (16, 16, 8, 8),
          "Synthetic camera no longer meets the near-plane gate")
    center, conic, _, _ = project([v[:1].astype(np.float64) for v in values], arrays["W2C"][0], arrays["intrinsics"][0])
    covariance = np.linalg.inv(conic[0])
    axes = (np.float32(fx) / depth) * np.exp(values[1][0, :2])
    cov32 = axes**2 + np.float32(.3)
    det32 = float(cov32.prod(dtype=np.float32))
    rho32 = float((cov32 / cov32.sum(dtype=np.float32)).prod(dtype=np.float32))
    rho64 = float(np.linalg.det(covariance) / np.trace(covariance)**2)
    radius = int(min(1000, np.ceil(3 * np.sqrt(np.linalg.eigvalsh(covariance).max()))))
    low = np.floor((center[0]-radius)/EDGE).astype(int).clip(0, 0)
    high = np.floor((center[0]+radius)/EDGE).astype(int).clip(0, 0)
    check(np.array_equal(center, [[8, 8]]) and np.array_equal(low, high) and radius == 769
          and det32 > 20_000 and 0 < rho32 < 6e-6 and 0 < rho64 < 6e-6 and
          np.allclose(covariance, np.diag(cov32), rtol=2e-6, atol=0),
          "Expected finite, visible, unclamped and well-inside-gate rows")
    return dict(depth=float(depth), eigen_radius_pixels=radius, covariance_diagonal_float32=cov32.tolist(),
                determinant_float32=det32, trace_normalized_determinant_float32=rho32,
                trace_normalized_determinant_float64=rho64, native_gate_rho_maximum=2**-15,
                selected_rows=POINTS, expected_native_list_interactions=POINTS,
                expected_directional_visits=POINTS**2, tiles_per_row=1)


def make_fixture(folder):
    folder.mkdir()
    storage = folder / "prepared"
    storage.mkdir()
    arrays = geometry()
    y, x = np.indices((EDGE, EDGE), dtype=np.uint8)
    rgb = np.stack((16*x, 16*y, 128 + 4*x), axis=-1)
    check(rgb.shape == SHAPE and rgb.dtype == np.uint8, "Unexpected synthetic RGB layout")
    frame_sha = sha256(rgb.tobytes()).digest()
    target = storage / "targets-000.rgb"
    target.write_bytes(rgb.tobytes())
    index = storage / "target-index.bin"
    index.write_bytes(frame_sha)
    source = storage / "geometry.npz"
    np.savez(source, **arrays)
    manifest = storage / "manifest.json"
    write_report(manifest, dict(version=1, format=FORMAT, geometry_sha256=digest(source),
                                target_index_sha256=digest(index)))
    protocol = folder / "protocol.json"
    write_report(protocol, dict(version=1, phase=int(STAGE), authoring="synthetic near-plane directional visit boundary",
                                source_photo_reads=0, views=[{"id": VIEW, "role": "train"}], seed=int(STAGE),
                                target_rgb_formula=["16*x", "16*y", "128+4*x"], target_frame_sha256=frame_sha.hex()))
    camera = {"id": VIEW, "role": "train"}
    descriptor = folder / "descriptor.json"
    spec = dict(version=4, backend=BACKEND, prepared_sha256=digest(manifest), protocol_sha256=digest(protocol),
                size=[EDGE, EDGE], seed=int(STAGE), views=[camera], sampler_order=[0])
    write_report(descriptor, spec)
    raw = digest(descriptor)
    with open_prepared(descriptor, raw, storage) as (observed, checked):
        check(observed == spec and np.array_equal(checked["targets"][0], rgb) and
              all(checked[field].tobytes() == arrays[field].tobytes() for field in arrays),
              "Production CPU authenticator observed different input bytes")
        proof = predict(checked)
    files = (descriptor, protocol, source, index, target, manifest)
    hashes = {str(path.relative_to(folder)): digest(path) for path in files}
    return descriptor, storage, dict(files=hashes, descriptor_sha256=raw, prepared_sha256=digest(manifest),
                                     identity=checkpoint_identity(raw), target_frame_sha256=frame_sha.hex(),
                                     target_bytes=rgb.nbytes, projection=proof)


def command(descriptor, storage, proof):
    return [sys.executable, "-E", "-m", MODULE, "--descriptor", str(descriptor),
            "--descriptor-sha256", proof["descriptor_sha256"], "--prepared", str(storage)]


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15 and
          all(digest(ROOT / file) == expected for file, expected in PINS.items()),
          "Unexpected directional visit stage, runtime or shared GPU policy")
    return [dict(stage=stage, kind="contracts", workload="directional-visit-cap", density=f"{POINTS}x{EDGE}x{EDGE}",
                 block=0, mode="over-visit-cap", seed=int(STAGE), gpu_ceiling=GPU_CEILING,
                 expected_native_list_interactions=POINTS, expected_directional_visits=POINTS**2)]


def rejected_child(directory, name, fd, descriptor, storage, proof):
    env = dict(os.environ, SPLAT_LEASE_FD=str(fd), SPLAT_LEASE_PID=str(os.getpid()))
    output = directory / f"{name}.private"
    stdout, stderr = (directory / f"{name}.{suffix}" for suffix in ("stdout.json", "stderr.log"))
    check(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss == 0, "Worker already launched a child")
    argv = [*command(descriptor, storage, proof), "--steps", "1", "--out", str(output)]
    start = perf_counter()
    with stdout.open("xb") as out_log, stderr.open("xb") as error_log:
        with subprocess.Popen(argv, cwd=ROOT, env=env, stdout=out_log, stderr=error_log, pass_fds=(fd,)) as child:
            try:
                code = child.wait(timeout=120)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
                raise
    wall = perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    check(require_inherited_lease() == fd and code == 1 and rss > 0 and wall > 0 and
          stdout.read_bytes() == b"" and stderr.read_text().strip() == STDERR and not os.path.lexists(output) and
          all(digest(descriptor.parent / key) == expected for key, expected in proof["files"].items()),
          "Public directional CLI failed for a different reason or produced output")
    return dict(module=MODULE, wall_seconds=wall, rss_bytes=rss, worker_pid=os.getpid(), cli_pid=child.pid,
                lease_inherited=True, returncode=code, stdout_sha256=digest(stdout), stderr_sha256=digest(stderr),
                error=STDERR, output_created=False, unchanged_fixture=True)


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected directional visit worker")
    directory, name = args.out.parent, label(job)
    wheels = json.loads((directory / "wheel_cache_manifest.json").read_bytes())
    check(wheels == json.loads((HERE / "phase291_320/wheels.json").read_bytes()) and not wheels["missing"],
          "Isolated dependencies differ")
    descriptor, storage, proof = make_fixture(directory / f"{name}.fixture")
    frozen = json.loads((HERE / PROOF).read_bytes())
    check(frozen["fixture"] == proof and frozen["worklist_control"] == worklist_control(),
          "Exact synthetic projection or worklist evidence differs")
    try:
        result = rejected_child(directory, name, fd, descriptor, storage, proof)
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums={field: result[field] for field in ("stdout_sha256", "stderr_sha256")}))
    return 0


def summarize(rows, stage):
    wrapped, = indexed(rows, jobs(stage)).values()
    result = wrapped["result"]
    check(result["lease_inherited"] and result["worker_pid"] != result["cli_pid"] and
          result["returncode"] == 1 and not result["output_created"] and result["error"] == STDERR,
          "Literal over-visit refusal evidence differs")
    return dict(**result, fresh_cli_children=1, training_source_photo_reads=0)


def main():
    cli = parser()
    cli.add_argument("--cpu-preflight", metavar="NEW_SYNTHETIC_DIRECTORY", type=Path)
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight is not None:
        jobs(STAGE)
        descriptor, storage, proof = make_fixture(args.cpu_preflight)
        validation = subprocess.run([*command(descriptor, storage, proof), "--validate-only"],
                                    cwd=ROOT, capture_output=True, text=True, check=True, timeout=120)
        receipt = json.loads(validation.stdout)
        check(validation.stderr == "" and receipt["status"] == "PASS" and receipt["version"] == 4 and
              receipt["identity"] == proof["identity"] and receipt["target_validation"] == "all_views" and
              receipt["training_views"] == 1 and receipt["start_step"] == 0 and
              not any(name == "mlx" or name.startswith("mlx.") for name in sys.modules),
              "Literal CPU validation or no-MLX preflight differs")
        write_report(args.out, dict(phase=int(STAGE), status="PASS", fixture=proof,
                                   worklist_control=worklist_control(), literal_cpu_validation=receipt))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Directional visit campaign must run fresh")
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, (
            CONTRACT, PROOF, "phase291_320/wheels.json", "run_phase297_replay.py", "run_phase334_kitchen_final.py",
            "run_phase181_matched_capacity.py", *(f"../../../../{path}" for path in PINS),
            "../../../../mlx_gs/prepared_train.py", "../../../../mlx_gs/preview_checkpoint.py",
            "../../../../mlx_gs/training/bounded_tiles_keyfix.py", "../../../../mlx_gs/training/directional_identity.py",
            "../../../../mlx_gs/training/deterministic_shape_directional.py", "../../../../mlx_gs/training/gradient_reference.py",
            "../../../../mlx_gs/training/practical_checkpoint.py", "../../../../mlx_gs/training/deterministic_shape.py",
            "../../../../mlx_gs/training/separable_loss.py", "../../../../mlx_gs/renderer/projection.py",
            "../../../../mlx_gs/renderer/renderer.py", "../../../../mlx_gs/renderer/projected_metal.py",
            "../../../../mlx_gs/core/gaussians.py"))


if __name__ == "__main__":
    sys.exit(main())
