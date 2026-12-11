"""Qualify bounded repeated corrected preview in the installed compact-loss wheel."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import numpy as np
from PIL import Image

import phase191_training_lease as training_lease
import phase385_installed_room as installed
import phase390_installed_compact_loss as compact
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, ROOT, command, digest, invariants, inventory, memory_pressure_gate
from qualification_common import metadata, write_report
from run_phase140_143 import label
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase297_replay import check
from run_phase334_kitchen_final import GPU_CEILING, shared_admission
from run_phase337_prepared_process_restart import child, read

sys.path.insert(0, str(ROOT))
from mlx_gs import prepared_train, preview_checkpoint as preview
from mlx_gs.prepared_train_streamed import read_geometry
from mlx_gs.training.gradient_reference import project

STAGE = "394"
OBSERVER = "phase394_observe_renderer"
SOURCE_OBSERVER = (
    "Testing.mlx3d_rasterizer_experiment.cpp_compat_opt_in_development.integration.phase291_320." + OBSERVER
)
CONTRACT = "phase291_320/PHASE394_RENDERER_COVERAGE_CONTRACT.md"
WHEELS = "phase291_320/wheels.json"
P376 = "phase376_directional_full_budget_readback.json"
P380 = "phase380_directional_room_restart_readback.json"
RESULTS = ROOT / "results/phase291-320"
SCENES = {
    "kitchen": {
        "report": "phase376-directional-full-budget-20261209-180332.json",
        "report_sha256": "858d79e95b138e3b96ef21884778495b6b916237b635fbe41dbc0ed1baefc6cf",
        "modes": ("to-600", "preview"), "phase": "376", "step": 600,
        "descriptor": "phase376-directional-full-budget-fixture-20261209-180126/descriptor.json",
        "storage": "phase341-streamed-kitchen-20261209-163521/prepared",
        "descriptor_sha256": "64eb50a790001b7ff89a0938ddbe3540e332ec8bd60b341538b8d70c7bb30b49",
        "readback": P376, "readback_sha256": "3b0f4fbf797e243aa16816c058fd2b803c72453a401d8ccc3b3beef26a38d357",
        "refs": (90, 49), "sizes": ((640, 480), (1024, 768)), "seed": 20402,
    },
    "room": {
        "report": "phase390-installed-compact-20261211-101429.json",
        "report_sha256": "e8b232db2778f33f5ab533740f08586bb534105c894ab1d83c3b906e08bcdceb",
        "modes": ("installed-resume", "installed-preview"), "phase": "390", "step": 241,
        "descriptor": "phase380-fresh-directional-room-20261209-181200/descriptor.json",
        "storage": "phase380-fresh-directional-room-20261209-181200/prepared",
        "descriptor_sha256": "5fb3d5fe6590a05533ca34b37360b30af90a6a83ab025338a200486955348633",
        "readback": P380, "readback_sha256": "945ccbbc1d1b458c4cba1071b587468fee36e5f98e630e2b40bca712282eb10d",
        "refs": (138, 168), "sizes": ((384, 256), (960, 640)), "seed": 38001,
    },
}
SOURCES = (*compact.SOURCES, CONTRACT, WHEELS, f"phase291_320/{OBSERVER}.py",
           f"phase291_320/{P376}", f"phase291_320/{P380}",
           *(f"../../../../mlx_gs/{name}" for name in (
               "preview_checkpoint.py", "prepared_train.py", "prepared_train_streamed.py",
               "training/gradient_reference.py", "training/practical_checkpoint.py",
               "training/bounded_tiles_keyfix.py", "training/bounded_tiles.py", "training/differentiable.py",
               "renderer/renderer.py", "renderer/projection.py", "renderer/projected_metal.py")))


def canonical(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def identity(data):
    return sha256(canonical(data)).hexdigest()


def read_verified(path, expected, limit=preview.DESCRIPTOR_LIMIT):
    return json.loads(preview.read_verified(path, expected, limit), object_pairs_hook=preview.unique_object)


def inputs(scene, root):
    entry = SCENES[scene]
    frozen = read_verified(HERE / "phase291_320" / entry["readback"], entry["readback_sha256"])
    report_path = root / entry["report"]
    report = read_verified(report_path, entry["report_sha256"], 32 * 2**20)
    check(report["phase"] == entry["phase"] and report["status"] == "PASS"
          and frozen["status"] == "VERIFIED", "Retained renderer parent did not pass")
    gate = report["matrix"]
    if scene == "room":
        check(gate["installed_wheel_sha256"] == compact.WHEEL and gate["exact_corrected_preview"]
              and gate["exact_restart"], "Room retained wheel, restart, or preview differs")
    else:
        check(gate["exact_recovery"] and frozen["supervisor_report_sha256"] == entry["report_sha256"],
              "Kitchen retained checkpoint provenance differs")
    endpoint, endpoint_result = installed.archive_worker(report_path, report, entry["modes"][0])
    previous, previous_result = installed.archive_worker(report_path, report, entry["modes"][1])
    png = previous / "preview.png"
    historical = read_verified(previous / "receipt.json", previous_result["receipt_sha256"])
    descriptor, header, fields = preview.load_preview(endpoint / "preview.json",
        endpoint_result["preview_descriptor_sha256"], endpoint / "model.splat")
    check(historical["frame_sha256"] == endpoint_result["preview_frame_sha256"]
          and historical["descriptor_sha256"] == endpoint_result["preview_descriptor_sha256"]
          and digest(png) == historical["png_sha256"] == frozen["preview_png_sha256"]
          and historical["checkpoint_sha256"] == descriptor["checkpoint_sha256"] == frozen["checkpoint_sha256"]
          and historical["camera_id"] == descriptor["camera"]["id"]
          and historical["renderer"] == descriptor["renderer"] == preview.KEYFIX_RENDERER
          and historical["size"] == descriptor["camera"]["size"] == list(entry["sizes"][0])
          and historical["step"] == header["steps"] == entry["step"]
          and historical["population"] == header["population"] == 4096, "Published model or anchor evidence differs")
    anchor = dict(frame_sha256=historical["frame_sha256"], png_sha256=historical["png_sha256"],
                  decoded_sha256=frozen["preview_decoded_rgb_sha256"],
                  interactions=historical["render"]["interactions"])
    return entry, endpoint / "model.splat", descriptor, fields, anchor


def camera_data(entry, root, descriptor):
    spec = read_verified(root / entry["descriptor"], entry["descriptor_sha256"])
    prepared_train.validate_descriptor(spec, streamed=True)
    check(prepared_train.training_identity(spec, entry["descriptor_sha256"]) == descriptor["identity"]
          and descriptor["provenance"] == {key: spec[key] for key in ("protocol_sha256", "prepared_sha256")}
          and all(view["role"] == "train" for view in spec["views"]), "Prepared renderer provenance differs")
    storage = root / entry["storage"]
    manifest = read_verified(storage / "manifest.json", spec["prepared_sha256"])
    geometry = read_geometry(preview.read_verified(storage / "geometry.npz", manifest["geometry_sha256"],
                                                   prepared_train.BUNDLE_LIMIT), len(spec["views"]))
    return spec, geometry, manifest["geometry_sha256"]


def estimate(fields, camera):
    """CPU-only planning diagnostic with a two-pixel headroom check."""
    pose = np.asarray(camera["w2c"], dtype=np.float64)
    values = [fields[k].astype(np.float64) for k in preview.codec.FIELDS]
    xy, conic, _, _ = project(values, pose, camera["intrinsics"])
    radii = np.ceil(3 * np.sqrt(np.linalg.eigvalsh(np.linalg.inv(conic))[:, -1])).clip(0, 1000)
    valid = (values[0] @ pose[:3, :3].T + pose[:3, 3])[:, 2] > .01
    edge = 16
    upper = (np.asarray(camera["size"]) + edge - 1) // edge - 1

    def count(extra):
        lo = np.floor((xy - (radii + extra)[:, None]) / edge).clip(0, upper)
        hi = np.floor((xy + (radii + extra)[:, None]) / edge).clip(0, upper)
        return int(np.prod(hi - lo + 1, axis=1)[valid].sum())

    nominal, padded = count(0), count(2)
    check(0 < nominal <= padded < 1_800_000, "Selected scene lacks CPU interaction headroom")
    return dict(nominal=nominal, padded_two_pixels=padded)


def fixture(scene, root):
    entry, checkpoint, descriptor, fields, anchor = inputs(scene, root)
    spec, geometry, geometry_sha = camera_data(entry, root, descriptor)
    descriptors, proof = [], []
    for view in entry["refs"]:
        native = prepared_train.preview_descriptor(spec, descriptor["identity"],
                                                  descriptor["checkpoint_sha256"], geometry, view)
        for size in entry["sizes"]:
            camera = native["camera"]
            scale = size[0] / camera["size"][0]
            check(scale == size[1] / camera["size"][1] and scale >= 1, "Unexpected change to camera field of view")
            half = np.array([0., 0., .5, .5])
            intrinsics = (np.array(camera["intrinsics"]) + half) * scale - half
            final = dict(native, camera=dict(camera, size=list(size), intrinsics=intrinsics.tolist()))
            preview.validate_descriptor(final)
            name = f"case-{len(descriptors)}"
            descriptors.append(final)
            proof.append(dict(name=name, descriptor_sha256=identity(final), camera=camera["id"], size=list(size),
                              cpu_interactions=estimate(fields, final["camera"])))
    check(descriptors[0] == descriptor and proof[0]["cpu_interactions"]["nominal"] == anchor["interactions"],
          "Current camera transform or CPU count differs from the historical anchor")
    return checkpoint, descriptors, dict(scene=scene, cases=proof, anchor=anchor, geometry_sha256=geometry_sha,
                                         checkpoint_sha256=descriptor["checkpoint_sha256"],
                                         parent_sha256=entry["report_sha256"])


def default_wheel(root):
    return root / "phase390-compact-wheel-20261211-101342" / f"{compact.package.PACKAGE}-{compact.package.TAG}.whl"


@contextmanager
def installed_environment():
    with compact.installed_environment() as work:
        target = installed.site_packages(work) / f"{OBSERVER}.py"
        with target.open("xb") as stream:
            stream.write((HERE / "phase291_320" / target.name).read_bytes())
        yield work, target


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15, "Unexpected qualification stage or admission threshold")
    root = Path(os.environ["PHASE394_RESULTS"])
    compact.wheel()
    rows = []
    for scene in SCENES:
        _, _, proof = fixture(scene, root)
        for mode in ("source", "installed"):
            rows.append(dict(stage=stage, kind="real", workload="corrected-renderer-coverage", scene=scene,
                             mode=mode, density=scene, block=len(rows), seed=SCENES[scene]["seed"],
                             gpu_ceiling=GPU_CEILING, fixture_sha256=identity(proof), wheel_sha256=compact.WHEEL,
                             observer_sha256=digest(HERE / f"phase291_320/{OBSERVER}.py")))
    return rows


def verify_render(job, process, rows, proof, target):
    cycles = 33 if job["mode"] == "installed" else 1
    count = len(proof["cases"])
    readings = rows["readings"]
    expected = [(i, case["name"]) for i in range(cycles) for case in proof["cases"]]
    check(rows["status"] == "PASS" and rows["pid"] == process["cli_pid"] and rows["scene"] == job["scene"]
          and rows["mode"] == job["mode"] and rows["cycles"] == cycles
          and rows["cache_limit_bytes"] == 6 * 2**30
          and [(r["cycle"], r["case"]) for r in readings] == expected,
          "Renderer observer identity or repeat order differs")
    stats, signatures = {}, {}
    for i, case in enumerate(proof["cases"]):
        name = case["name"]
        first = readings[i]
        signature = {k: first[k] for k in ("frame_sha256", "png_sha256", "decoded_sha256", "interactions")}
        image_path = target / name / "preview.png"
        published = read(target / name / "receipt.json")
        with Image.open(image_path, formats=("PNG",)) as image:
            check(image.mode == "RGB" and list(image.size) == case["size"]
                  and sha256(image.tobytes()).hexdigest() == signature["decoded_sha256"],
                  "Unexpected published RGB payload")
        check(published == dict(case=name, descriptor_sha256=case["descriptor_sha256"],
                                frame_sha256=signature["frame_sha256"], png_sha256=digest(image_path))
              and published["png_sha256"] == signature["png_sha256"],
              "Installed PNG evidence differs from its receipt")
        selected = readings[i::count]
        check(all(all(row[k] == signature[k] for k in ("frame_sha256", "decoded_sha256", "interactions"))
                  and row["device"] == "Apple M4" and 0 < row["interactions"] <= 2_000_000
                  and row["memory"]["active_bytes"] + row["memory"]["cache_bytes"] <= 13 * 2**30
                  and np.isfinite(row["seconds"]) and row["seconds"] > 0 for row in selected),
              "Repeated previews differ or exceed resource limits")
        signatures[name] = signature
        warm = [row["seconds"] * 1000 for row in selected[1:]]
        stats[name] = dict(cold_ms=first["seconds"] * 1000, repeat_count=len(warm),
                           warm_p50_ms=float(np.median(warm)) if warm else None,
                           warm_p95_ms=float(np.quantile(warm, .95)) if warm else None)
    check(signatures["case-0"] == proof["anchor"], "Historical float RGB, PNG, or interaction anchor differs")
    return signatures, stats


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE) and read(args.out.parent / "wheel_cache_manifest.json") == read(HERE / WHEELS),
          "Renderer worker or offline dependencies differ")
    checkpoint, descriptors, proof = fixture(job["scene"], Path(os.environ["PHASE394_RESULTS"]))
    check(identity(proof) == job["fixture_sha256"], "Renderer fixture changed before child launch")
    directory, name = args.out.parent, label(job)
    fixture_dir = directory / (name + ".fixture")
    fixture_dir.mkdir(mode=0o700)
    scheduled = []
    for case, descriptor in zip(proof["cases"], descriptors, strict=True):
        spec = fixture_dir / (case["name"] + ".json")
        with spec.open("xb") as stream:
            stream.write(canonical(descriptor))
        scheduled.append(dict(name=case["name"], descriptor_sha256=digest(spec)))
    manifest = fixture_dir / "schedule.json"
    write_report(manifest, dict(scene=job["scene"], cases=scheduled))
    out = directory / (name + ".private")
    arguments = [job["mode"], str(manifest), digest(manifest), str(checkpoint), str(out)]
    try:
        if job["mode"] == "installed":
            observer = installed.site_packages(Path(os.environ["PHASE344_WORK"])) / f"{OBSERVER}.py"
            check(digest(observer) == job["observer_sha256"], "Installed renderer observer differs")
            with patch.object(installed.installed_v4, "package", compact.package):
                process, data = installed.installed_v4.launch(
                    directory, name, fd, OBSERVER, arguments, installed.installed_v4.PREVIEW_REQUIRED)
        else:
            process = child(directory, name, fd, SOURCE_OBSERVER, arguments)
            data = read(directory / (name + ".stdout.json"))
        signatures, timing = verify_render(job, process, data, proof, out)
        free = memory_pressure_gate()
        rc, thermal, _ = command(["pmset", "-g", "therm"], timeout=10)
        check(not rc and thermal.strip() and not any(term in thermal.lower() for term in ("critical", "severe"))
              and require_inherited_lease() == fd, "Renderer post-run thermal or lease check failed")
    finally:
        sleep(4)
    result = dict(process=process, scene=job["scene"], mode=job["mode"], signatures=signatures, timing=timing,
                  observations=len(data["readings"]), sample_peak_live_cache_bytes=max(
                      row["memory"]["active_bytes"] + row["memory"]["cache_bytes"] for row in data["readings"]),
                  ending_free_pct=free, ending_thermal=thermal.strip(), fixture=proof)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums={k: process[k] for k in ("stdout_sha256", "stderr_sha256")}))
    return 0


def summarize(rows, stage):
    records = [row["result"] for row in indexed(rows, jobs(stage)).values()]
    matrix = {}
    for scene in SCENES:
        group = {row["mode"]: row for row in records if row["scene"] == scene}
        source, wheel = group["source"], group["installed"]
        check(source["signatures"] == wheel["signatures"] and source["fixture"] == wheel["fixture"]
              and source["observations"] == 4 and wheel["observations"] == 132,
              "Installed and source previews differ")
        matrix[scene] = group
    check(len({row["process"][k] for row in records for k in ("worker_pid", "cli_pid")}) == 8
          and all(row["process"]["lease_inherited"] for row in records), "Expected four fresh admitted children")
    return dict(installed_wheel_sha256=compact.WHEEL, exact_source_installed=True, exact_historical_anchors=True,
                cases=8, installed_frames=264, source_image_reads=0, dev_reads=0, final_reads=0, matrix=matrix)


def main():
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    check(args.resume_from is None and args.stop_after is None, "Require all four fresh renderer workers")
    root = Path(os.environ.get("PHASE394_RESULTS", RESULTS)).resolve(strict=True)
    env = dict(PHASE394_RESULTS=str(root), PHASE390_WHEEL=os.environ.get("PHASE390_WHEEL", str(default_wheel(root))))
    with patch.dict(os.environ, env):
        if args.cpu_preflight:
            write_report(args.out, dict(status="PASS", phase=STAGE, jobs=jobs(STAGE),
                                       fixtures={scene: fixture(scene, root)[2] for scene in SCENES},
                                       native_mlx_imported=any(m.startswith("mlx.") for m in sys.modules),
                                       source_image_reads=0, dev_reads=0, final_reads=0))
            return 0
        rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
        check(args.attest_m4 and rc == 0 and cpu.strip() == "Apple M4", "Require the verified Apple M4 host")
        with (installed_environment(), patch.object(admission, "CEILING", GPU_CEILING),
              patch.object(training_lease, "stable_gate", shared_admission)):
            return campaign(args, STAGE, Path(__file__).name, jobs, summarize, tuple(dict.fromkeys(SOURCES)))


if __name__ == "__main__":
    sys.exit(main())
