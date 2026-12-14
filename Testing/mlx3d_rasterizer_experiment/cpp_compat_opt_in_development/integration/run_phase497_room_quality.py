"""Fresh, guarded SH0 snapshots from the first certified 475G recovery."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import numpy as np

import phase140_gpu_lease as lease
import phase388_cold_restart as recovery
import phase412_gpu_admission as guard
import run_phase392_kitchen_dev_score as prior
import run_phase475g_workflow as workflow
from phase295_prepare_sh0 import pose, raster_intrinsics
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase297_replay import check, resource
from mlx_gs import prepared_train, preview_checkpoint as preview
from mlx_gs.prepared_train_streamed import open_prepared
from mlx_gs.training import practical_checkpoint as codec

STAGE = "497"
STEPS = (0, 239, 255)
ROOT = "PHASE497_ROOT"
WORKFLOW = "473de85722ae162a03f43c6536b46b45739f41c43dabed7ff017cba0594e080f"
AUDIT = "9ecfdd86a7cf34e3b48d907fbf77bfc9821dc166f88c4d8d34bdd3a01ee94be3"
FINAL = "3d2bc2445e73f087a725351f231e3893b06d1581e367627a3038f557d1f82569"
SPLIT = "adce91b1fb6ee72c700b60c729d5942db96ab9ceb0348292dbe07593f28f8952"
SUPPORT = ("phase496-support-20261214-193418.json", "34f6d93a40193e1baf557cae2841e9430de4edd54d28971ac3f5d861d715809e")
DEVELOPMENT = ("", "")
DOC = HERE / "phase291_320"
SOURCES = tuple(dict.fromkeys((*prior.SOURCES, *workflow.SOURCES, *guard.profile.SOURCES,
    "phase291_320/PHASE497_CONTRACT.md", "phase291_320/PHASE496_CONTRACT.md",
    "phase291_320/phase496_room.py", "phase291_320/phase325_room_metadata_split.json",
    "phase295_prepare_sh0.py", "phase412_gpu_admission.py", "phase388_cold_restart.py",
    "run_phase392_kitchen_dev_score.py", Path(__file__).name)))
BYTES = 384 * 256 * 3
CACHE = 6 * 2**30


def fingerprint(value):
    return sha256(json.dumps(value, allow_nan=False, sort_keys=True).encode()).hexdigest()


def root():
    return Path(os.environ[ROOT]).resolve(strict=True)


def pack():
    return root() / "phase475g-pack-20261214-184244" / "packed"


def reviewed(pair):
    name, pin = pair
    check(name and Path(name).name == name and preview.SHA256.fullmatch(pin), "Missing reviewed Phase 496 pin")
    data = prior.read_json(root() / name, pin, 4 << 20)
    check(data["phase"] == 496 and data["script_sha256"] == digest(DOC / "phase496_room.py") and
          data["split_sha256"] == SPLIT and data["audit_sha256"] == AUDIT and
          data["source_train_reads"] == data["final_reads"] == 0 and data["final_roles_sealed"] == 41,
          "Wrong localization lineage")
    return data


def eligibility():
    support = reviewed(SUPPORT)
    check(support["mode"] == "support" and support["dev_reads"] == 0 and
          support["status"] in ("PASS", "INSUFFICIENT"), "Invalid geometry verdict")
    if support["status"] == "INSUFFICIENT":
        check(DEVELOPMENT == ("", ""), "Development seal violated")
        return None
    data = reviewed(DEVELOPMENT)
    check(data["mode"] == "development" and data["support_sha256"] == SUPPORT[1] and
          data["dev_reads"] == 15 and data["status"] in ("PASS", "FAIL"), "Wrong localization receipt")
    split = prior.read_json(DOC / "phase325_room_metadata_split.json", SPLIT, 2 << 20)
    names = sorted(v["name"] for v in split["views"] if v["role"] == "dev")
    check(len(names) == 15 and sorted([*data["poses"], *data["rejected"]]) == names and
          (data["status"] == "PASS") == (len(data["poses"]) == 15), "Incomplete development accounting")
    if data["status"] == "FAIL":
        return None
    poses = [data["poses"][name] for name in names]
    for name, item in zip(names, poses, strict=True):
        q = item["quality"]
        check(Path(name).name == item["name"] == name and item["role"] == "dev" and
              item["model"] == "PINHOLE" and item["image_size"] == [1557, 1038] and
              data["attempts"][name][-1]["accepted"] and q["inliers"] >= 50 and q["inlier_ratio"] >= .25 and
              q["p95_error_px"] <= 4 and q["occupied_cells"] >= 4 and min(q["image_span"]) >= .15,
              "Unqualified development view")
    return poses


def prepare_dev(args):
    from PIL import Image
    poses = eligibility()
    check(poses is not None and args.images.resolve(strict=True).name == "images_2", "No development approval")
    args.out.mkdir(mode=0o700)
    rows = []
    for index, item in enumerate(poses):
        raw = preview.read_verified(args.images / item["name"], item["sha256"], 16 << 20)
        with Image.open(BytesIO(raw)) as im:
            check(im.size == (1557, 1038) and im.format == "JPEG", "Expected native development JPEG")
            payload = im.convert("RGB").resize((384, 256), Image.Resampling.LANCZOS).tobytes()
        name = f"dev-{index:04d}.rgb"
        with (args.out / name).open("xb") as output:
            output.write(payload)
        rows.append(dict(file=name, source_sha256=item["sha256"], target_sha256=sha256(payload).hexdigest()))
    write_report(args.out / "manifest.json", dict(localization_sha256=DEVELOPMENT[1], views=rows,
                 source_train_reads=0, dev_reads=15, final_reads=0, resize="RGB LANCZOS 384x256"))
    return 0


def authenticated(path, pin, stage, count):
    with patch.dict(os.environ, PHASE497_ARCHIVE=str(path)):
        report, folder = recovery.archived_supervisor("PHASE497_ARCHIVE", pin, stage, count)
    rows = recovery.authenticated_workers(report, folder, lambda job: True)
    check(report["lock_events"][-1]["event"] == "owner_closed" and len(rows) == count and
          all(digest(HERE / name) == sha for name, sha in report["manifest"]["scripts"].items()) and
          all(Path(r["checkpoint"]["original"]).resolve(strict=True) == folder for r in rows),
          "Archive, worker admission or sources changed")
    return report, folder, rows


def states():
    report, folder, rows = authenticated(root() / "phase475g-workflow-20261214-184327.json", WORKFLOW, "475G", 4)
    jobs = [row["result"]["job"] for row in rows]
    pack_pin = jobs[0]["preparation_sha256"]
    with patch.dict(os.environ, ROOM475_PACK=str(pack().parent), ROOM475_PACK_SHA=pack_pin, ROOM475_AUDIT_SHA=AUDIT):
        check(jobs == workflow.jobs("475G") and workflow.summarize(rows, "475G") == report["matrix"],
              "Wrong cold restart controls")
        desc, store, spec, preparation = workflow.inputs()
    raw = jobs[0]["descriptor_sha256"]
    identity = prepared_train.training_identity(spec, raw)
    models, pins, witness = {}, {}, {}
    for index, step in ((1, 239), (2, 255)):
        out, receipt = workflow.old.prior(folder, jobs[index])
        check(receipt == report["matrix"]["rows"][index], "Recovery receipt differs")
        pins[str(step)] = receipt["checkpoint_sha256"]
        witness[str(step)] = receipt["preview_frame_sha256"]
        header, arrays = codec.load(out / "model.splat", identity)
        runtime = header["runtime"]
        check(header["steps"] == step and header["sh"] == 0 and len(arrays) == 19 and
              runtime["edits"] == step // 120 and runtime["seed"] == spec["seed"] and
              runtime["sampler_order"] == spec["sampler_order"], "Recovered checkpoint state differs")
        models[step] = {key: arrays["parameter_" + key] for key in codec.FIELDS}
    check(pins["255"] == FINAL, "Wrong recovery endpoint")
    with open_prepared(desc, raw, store) as (checked, arrays):
        check(spec == checked, "Prepared descriptor changed")
        models[0] = {key: arrays[key] for key in codec.FIELDS}
        pins["0"] = preparation["geometry_sha256"]
        cameras = [prepared_train.preview_descriptor(spec, identity, pins["0"], arrays, i)["camera"]
                   for i in range(255)]
        hashes = arrays["targets"].hashes
        training = [dict(camera=cam, target_sha256=hashes[i*32:i*32+32].hex()) for i, cam in enumerate(cameras)]
    return raw, spec, preparation, pack_pin, models, pins, witness, training


def dev_dir():
    return Path(os.environ["PHASE497_DEV"]).resolve(strict=True)


def development_views(poses, geometry, training):
    bundle = prior.read_json(dev_dir() / "manifest.json", os.environ["PHASE497_DEV_SHA"], 1 << 20)
    check(bundle["localization_sha256"] == DEVELOPMENT[1] and bundle["dev_reads"] == len(poses) == 15 and
          bundle["final_reads"] == bundle["source_train_reads"] == 0, "Wrong development companion")
    center, radius = np.array(geometry["center"]), geometry["radius"]
    check(center.shape == (3,) and np.isfinite(center).all() and np.isfinite(radius) and radius > 1e-8,
          "Invalid Room normalization")
    views = []
    for i, (item, target) in enumerate(zip(poses, bundle["views"], strict=True)):
        check(target["file"] == f"dev-{i:04d}.rgb" and target["source_sha256"] == item["sha256"] and
              preview.SHA256.fullmatch(target["target_sha256"]), "Wrong development source")
        k = raster_intrinsics(item["intrinsics"], item["image_size"], (384, 256))
        check(k.tolist() == training[0]["camera"]["intrinsics"], "Changed calibration")
        r, t = pose(item["qvec"], item["tvec"])
        matrix = np.eye(4, dtype=np.float32)
        matrix[:3, :3] = r
        matrix[:3, 3] = (r @ center + t) / radius
        camera = dict(id=f"dev-{i:04d}", role="dev", size=[384, 256], intrinsics=k.tolist(), w2c=matrix.tolist())
        views.append(dict(camera=camera, target_sha256=target["target_sha256"]))
    return views


def descriptor(job, spec, view, step):
    desc = dict(version=2, renderer=preview.KEYFIX_RENDERER, checkpoint_sha256=job["states"][str(step)],
                identity=prepared_train.training_identity(spec, job["descriptor_sha256"]),
                provenance={k: spec[k] for k in ("protocol_sha256", "prepared_sha256")}, camera=view["camera"])
    preview.validate_descriptor(desc)
    return desc


def bind():
    poses = eligibility()
    raw, spec, record, pack_pin, models, pins, witness, training = states()
    views = training if poses is None else development_views(poses, record["initial_geometry"], training)
    role = "train" if poses is None else "dev"
    scope = "training-diagnostic" if poses is None else "development"
    job = dict(stage=STAGE, kind="real", workload="room-quality", density="4096x384x256", block=0, mode=scope,
               seed=spec["seed"], gpu_ceiling=15, descriptor_sha256=raw, prepared_sha256=spec["prepared_sha256"],
               preparation_sha256=pack_pin, workflow_sha256=WORKFLOW, audit_sha256=AUDIT, states=pins,
               support_sha256=SUPPORT[1], localization_sha256=DEVELOPMENT[1], train_0251_witness=witness,
               companion_sha256=os.environ["PHASE497_DEV_SHA"] if poses is not None else None,
               role=role, views=len(views), view_manifest_sha256=fingerprint(views))
    for i, view in enumerate(views):
        check(view["camera"]["id"] == f"{role}-{i:04d}" and view["camera"]["role"] == role, "Wrong role")
        descriptor(job, spec, view, 0)
    return job, spec, models, views


def targets(job, views):
    if job["role"] == "dev":
        return [np.frombuffer(preview.read_verified(dev_dir() / (v["camera"]["id"] + ".rgb"),
                                                   v["target_sha256"], BYTES), np.uint8).reshape(256, 384, 3)
                for v in views]
    with open_prepared(pack() / "descriptor.json", job["descriptor_sha256"], pack() / "prepared") as (_, arrays):
        return [arrays["targets"][i] for i in range(len(views))]


def preflight(job):
    check("mlx.core" not in sys.modules, "Unexpected MLX import")
    return dict(status="PASS", phase=STAGE, jobs=[job], image_reads=0,
                source_sha256={name: digest(HERE / name) for name in SOURCES})


def verified_job(job):
    pin = os.environ["PHASE497_PREFLIGHT_SHA"]
    proof = prior.read_json(Path(os.environ["PHASE497_PREFLIGHT"]), pin, 2 << 20)
    check(proof == preflight(job), "Reviewed CPU preflight differs")
    return dict(job, preflight_sha256=pin)


def aggregate(views, rows):
    ids = tuple(v["camera"]["id"] for v in views)
    with patch.object(prior, "VIEW_IDS", ids):
        return prior.aggregate(rows)


def evaluate(mx, job, spec, models, views, directory):
    before = resource(mx)
    pixels = targets(job, views)
    for rgb, view in zip(pixels, views, strict=True):
        check(rgb.dtype == np.uint8 and rgb.shape == (256, 384, 3) and
              sha256(rgb.tobytes()).hexdigest() == view["target_sha256"], "Unexpected target pixels")
    evidence = directory / "room-scores.jsonl"
    scores, samples, peak = [], [], 0
    with evidence.open("x") as stream:
        for step in STEPS:
            rows = []
            for i, (view, rgb) in enumerate(zip(views, pixels, strict=True)):
                if i % 16 == 0:
                    samples.append(dict(step=step, before_view=i, **guard.host_guard()))
                frame, info = preview.render_frame(descriptor(job, spec, view, step), models[step])
                check(info["device"] == "Apple M4" and 0 < info["interactions"] <= 2_000_000,
                      "M4 or interaction gate")
                metrics = prior.score_metrics(mx, frame, mx.array(rgb.astype(np.float32) / np.float32(255)))
                allocator = prior.memory(mx)
                peak = max(peak, allocator["active"] + allocator["cache"])
                row = dict(view=view["camera"]["id"], frame_sha256=sha256(frame.tobytes()).hexdigest(),
                           interactions=info["interactions"], **metrics)
                if row["view"] == "train-0251" and step:
                    check(row["frame_sha256"] == job["train_0251_witness"][str(step)], "475G preview mismatch")
                rows.append(row)
                stream.write(json.dumps(dict(step=step, allocator=allocator, **row), sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            samples.append(dict(step=step, before_view=len(views), **guard.host_guard()))
            scores.append(dict(step=step, per_view=rows, **aggregate(views, rows)))
    return dict(scores=scores, score_sha256=digest(evidence), worker_pid=os.getpid(), host_samples=samples,
                resources=[before, resource(mx)], peak_sampled_bytes=peak, configured_cache_limit_bytes=CACHE,
                development_target_reads=len(views) if job["role"] == "dev" else 0,
                training_target_reads=len(views) if job["role"] == "train" else 0,
                final_image_reads=0, raw_image_reads=0, scope=job["mode"])


def worker(args):
    fd = lease.require_inherited_lease()
    job, spec, models, views = bind()
    job = verified_job(job)
    check(job == json.loads(args.worker), "Unexpected worker")
    wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
    check(wheels == json.loads((DOC / "wheels.json").read_bytes()) and not wheels["missing"], "Wheel inventory")
    guard.host_guard()
    import mlx.core as mx

    mx.set_cache_limit(CACHE)
    try:
        with mx.stream(mx.gpu):
            result = evaluate(mx, job, spec, models, views, args.out.parent)
        check(mx.set_cache_limit(CACHE) == CACHE and lease.require_inherited_lease() == fd, "Cache or lease changed")
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=prior.hash_inventory(inventory()), result=result,
                               output_checksums=dict(result=fingerprint(result), scores=result["score_sha256"])))
    return 0


def validate(matrix, job, views, directory):
    expected = len(views)
    check(matrix["scope"] == job["mode"] and matrix["configured_cache_limit_bytes"] == CACHE and
          matrix["development_target_reads"] == (expected if job["role"] == "dev" else 0) and
          matrix["training_target_reads"] == (expected if job["role"] == "train" else 0) and
          matrix["raw_image_reads"] == matrix["final_image_reads"] == 0, "Wrong scope or cache")
    host = matrix["host_samples"]
    check([(h["step"], h["before_view"]) for h in host] ==
          [(s, i) for s in STEPS for i in (*range(0, expected, 16), expected)] and
          all(h["thermal"] and h["legacy_workers"] == [] and 20 <= h["free_memory_pct"] <= 100 for h in host),
          "Incomplete host coverage")
    log = preview.read_verified(directory / "room-scores.jsonl", matrix["score_sha256"], 4 << 20)
    lines, peak = iter(log.splitlines()), 0
    for score, step in zip(matrix["scores"], STEPS, strict=True):
        rows = score["per_view"]
        check(score == dict(step=step, per_view=rows, **aggregate(views, rows)), "Score recomputation failed")
        for row in rows:
            detail = json.loads(next(lines), object_pairs_hook=preview.unique_object)
            mem = detail.pop("allocator")
            check(detail == dict(step=step, **row) and 0 <= mem["active"] <= mem["peak"] and mem["cache"] >= 0 and
                  mem["rss"] > 0 and 0 < row["interactions"] <= 2_000_000 and preview.SHA256.fullmatch(row["frame_sha256"]),
                  "Invalid frame or memory evidence")
            peak = max(peak, mem["active"] + mem["cache"])
    check(next(lines, None) is None and peak == matrix["peak_sampled_bytes"] <= 13 * 2**30, "Score log coverage")


def compare(args, job, views):
    scores, pids, paths = [], set(), set()
    for path, pin in zip(args.compare, args.pins, strict=True):
        report, directory, (row,) = authenticated(path.resolve(strict=True), pin, STAGE, 1)
        matrix = report["matrix"]
        check(row["result"]["job"] == job and row["result"]["result"] == matrix and
              row["result"]["output_checksums"] == dict(result=fingerprint(matrix), scores=matrix["score_sha256"]),
              "Score worker differs")
        validate(matrix, job, views, directory)
        paths.add(directory)
        pids.add(matrix["worker_pid"])
        scores.append(matrix["scores"])
    check(len(paths) == len(pids) == len(set(args.pins)) == 2, "Two independent launches required")
    equal = fingerprint(scores[0]) == fingerprint(scores[1])
    write_report(args.out, dict(status="PASS" if equal else "FAIL", phase=STAGE, reports=args.pins,
                 scope=job["mode"], exact=equal, frames_per_run=3 * len(views),
                 scores_sha256=list(map(fingerprint, scores)), summaries=[
                     [{k: row[k] for k in ("step", "psnr", "ssim")} for row in series] for series in scores]))
    return 0 if equal else 1


def bounded_child(argv, log, fd, env, cwd):
    import shlex
    import subprocess

    argv = list(map(str, argv))
    child_env = dict(env, SPLAT_LEASE_FD=str(fd), SPLAT_LEASE_PID=str(os.getpid()))
    with log.open("x") as out:
        print("COMMAND:", shlex.join(argv), file=out, flush=True)
        return subprocess.run(argv, cwd=cwd, env=child_env, pass_fds=(fd,), timeout=240,
                              stdout=out, stderr=subprocess.STDOUT).returncode


def main():
    os.umask(0o077)
    cli = prior.parser()
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--prepare-dev", action="store_true")
    mode.add_argument("--cpu-preflight", action="store_true")
    mode.add_argument("--compare", type=Path, nargs=2)
    cli.add_argument("--images", type=Path)
    cli.add_argument("--pins", nargs=2)
    args = cli.parse_args()
    check(not os.path.lexists(args.out) and args.stop_after is args.resume_from is None and
          sum(map(bool, [args.prepare_dev, args.cpu_preflight, args.compare, args.worker, args.attest_m4])) == 1 and
          bool(args.compare) == bool(args.pins) and bool(args.images) == args.prepare_dev,
          "Select one fresh operation")
    if args.prepare_dev:
        return prepare_dev(args)
    if args.worker:
        return worker(args)
    job, _, _, views = bind()
    if args.cpu_preflight:
        write_report(args.out, preflight(job))
        return 0
    job = verified_job(job)
    if args.compare:
        return compare(args, job, views)
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(args.attest_m4 and rc == 0 and cpu.strip() == "Apple M4", "Verified Apple M4 host required")

    def summarize(rows, stage):
        row, = prior.indexed(rows, [job]).values()
        matrix = row["result"]
        validate(matrix, job, views, Path(rows[0]["checkpoint"]["original"]))
        return matrix

    with (patch.object(lease, "LEGACY", guard.LEGACY), patch.object(lease, "legacy_pids", guard.campaign_legacy_pids),
          patch.object(prior.training_lease.harness, "run_child", bounded_child),
          patch.object(prior.admission, "CEILING", 15), patch.object(prior.training_lease, "stable_gate", guard.admission)):
        return prior.campaign(args, STAGE, Path(__file__).name, lambda stage: [job], summarize, SOURCES)


if __name__ == "__main__":
    sys.exit(main())
