"""Build an explicit private fixed forward filter from the exact Phase 404 wheel."""

import argparse
import base64
import csv
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import build_phase404_subgroup_tiles_wheel as base
from phase291_320 import phase409_fixed_filter as candidate
from qualification_common import HERE, ROOT, digest

DIST = base.DIST
VERSION = "0.5.0.dev414"
PACKAGE = DIST.replace("-", "_") + "-" + VERSION
TAG = base.TAG
REQUIREMENTS = base.REQUIREMENTS
METADATA = base.METADATA.replace(base.VERSION, VERSION).replace(
    "compact-loss and subgroup-tile", "compact-loss, subgroup-tile and fixed-filter",
)
ENTRY = "mlx_gs.prepared_train_fixed_filter"
ENTRY_PATH = "prepared_train_fixed_filter.py"
SHADER_PATH = "training/fixed_filter_experimental.py"
FILES = (*base.FILES, ENTRY_PATH, SHADER_PATH)
RESULTS = ROOT / "results/phase291-320"
BASE_WHEEL = RESULTS / "phase404-subgroup-wheel-20261214-071433" / f"{base.PACKAGE}-{TAG}.whl"
BASE_SHA256 = "cf4e257150d466a115a1659933c133b69626db9b882065ea6d1f1151e71c2f90"
BASE_CPU = RESULTS / "phase404-subgroup-installed-cpu-20261214-071433.json"
BASE_CPU_SHA = "4c41711554a3d5cf355a730a211e632c999ffe24ff84f8c0c95005c16985f7f1"
ENTRY_SOURCE = HERE / "phase291_320/phase414_fixed_filter_entry.py"
ENTRY_SHA256 = "8487325592bc7cbeb7d65d8405d32b1d1fba51524977dcecf2e86a1297c07166"
CANDIDATE_SOURCE = HERE / "phase291_320/phase409_fixed_filter.py"
CANDIDATE_SHA256 = "6999fc300439945289de02bcf27962a213e30ee6340f39a62c0e02bb1a8cbdf4"
GENERATED_PAYLOAD_SHA256 = "972f57701afb2e9a47cb2f046f8919e65213ad8f588f576f2583de4c8ad3039f"
PINS = {
    "412": "cd22b48ac2547eff1526cf7879be332996809cb3f1c4b2037d97885b08a48a7f",
    "413": "b7ce2534376a18149eaf3d98021769e68fc9c0e9f909c0b0d049699f21b30488",
}
require = base.require
TILE_SHA256 = base.TILE_SHA256
HEADER_SHA256 = base.HEADER_SHA256


def added_payload():
    # Copy only the frozen kernel helpers and statically append the Phase 409
    # forward substitution over Phase 387. No source evaluation at installation.
    entry = ENTRY_SOURCE.read_bytes()
    require(sha256(entry).hexdigest() == ENTRY_SHA256 and digest(CANDIDATE_SOURCE) == CANDIDATE_SHA256,
            "Fixed filter entry or source differs")
    raw = CANDIDATE_SOURCE.read_text()
    text = ("from functools import lru_cache\n\n" + raw[raw.index("SHAPES ="):raw.index("def derived()")] +
            raw[raw.index("@lru_cache"):raw.index("def make_loss()")] + candidate.derived())
    require(sha256(text.encode()).hexdigest() == GENERATED_PAYLOAD_SHA256,
            "Fixed filter installed serialization differs")
    compile(text, SHADER_PATH, "exec")
    return {ENTRY_PATH: entry, SHADER_PATH: text.encode()}


def source_inventory():
    original = base.source_inventory()
    require(set(original) == set(base.FILES) and len(original) == 34 and not set(FILES[-2:]) & original.keys(),
            "Phase 404 installed module inventory differs")
    return {**original, **{name: sha256(data).hexdigest() for name, data in added_payload().items()}}


def base_wheel_path(override=None):
    path = Path(override or os.environ.get("PHASE414_BASE_WHEEL", str(BASE_WHEEL))).resolve(strict=True)
    require(path.name == BASE_WHEEL.name and digest(path) == BASE_SHA256, "Frozen Phase 404 wheel differs")
    return path


def inherited_payload(path):
    info = base.PACKAGE + ".dist-info/"
    with ZipFile(path) as archive:
        names = archive.namelist()
        allowed = {"mlx_gs/" + name for name in base.FILES} | {info + n for n in ("METADATA", "WHEEL", "RECORD")}
        require(len(names) == len(allowed) and set(names) == allowed
                and archive.read(info + "METADATA").decode() == base.METADATA,
                "Phase 404 wheel metadata or member inventory differs")
        return {name: archive.read("mlx_gs/" + name) for name in base.FILES}


def eligibility():
    require(all(len(value) == 64 for value in PINS.values()), "Require reviewed Kitchen and Room pins")
    import phase388_cold_restart as recovery
    import run_phase412_kitchen_sustained_filter as kitchen
    import run_phase413_room_filter as room

    require(digest(BASE_CPU) == BASE_CPU_SHA and json.loads(BASE_CPU.read_bytes())["wheel_sha256"] ==
            digest(base_wheel_path()) == BASE_SHA256, "Phase 404 CPU receipt or wheel differs")
    proof = candidate.cpu_preflight()
    evidence = {}
    for phase, runner, count in (("412", kitchen, 6), ("413", room, 3)):
        report, directory = recovery.archived_supervisor(f"PHASE414_P{phase}_REPORT", PINS[phase], phase, count)
        workers = recovery.authenticated_workers(report, directory, lambda job: job["workload"] == runner.WORKLOAD)
        scripts = report["manifest"]["scripts"]
        require(len(workers) == count and Path(report["artifacts"]).resolve(strict=True) == directory and
                report["lock_events"][-1]["event"] == "owner_closed" and
                scripts["phase291_320/phase409_fixed_filter.py"] == CANDIDATE_SHA256 and
                all(digest(HERE / name) == value for name, value in scripts.items()) and
                all(w["result"]["job"]["filter_proof"] == proof and
                    w["result"]["job"]["shader_sha256"] == TILE_SHA256 and
                    Path(w["checkpoint"]["original"]).resolve(strict=True) == directory for w in workers),
                f"Phase {phase} source, lease or worker differs")
        matrix = runner.summarize([w["result"]["result"] for w in workers])
        require(matrix == report["matrix"] and matrix["exact_gate"] and
                (phase == "413" or (matrix["cost_gate"] and matrix["jitter_gate"])),
                f"Phase {phase} qualification differs")
        evidence[phase] = dict(supervisor_sha256=PINS[phase], fresh_workers=count,
                               worker_sha256=[w["checkpoint"]["report_sha"] for w in workers])
    return dict(reports=evidence, filter_proof=proof, tile_sha256=TILE_SHA256, phase404_cpu_sha256=BASE_CPU_SHA)


def build(destination):
    eligibility()
    expected = source_inventory()
    payload = {**inherited_payload(base_wheel_path()), **added_payload()}
    require({name: sha256(data).hexdigest() for name, data in payload.items()} == expected,
            "Attempted to change a preserved module or pinned addition")
    files = {"mlx_gs/" + name: data for name, data in payload.items()}
    info = PACKAGE + ".dist-info/"
    files[info + "METADATA"] = METADATA.encode()
    files[info + "WHEEL"] = f"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: {TAG}\n".encode()
    manifest = StringIO()
    record = csv.writer(manifest)
    for name, data in files.items():
        checksum = base64.urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
        record.writerow((name, "sha256=" + checksum, len(data)))
    record.writerow((info + "RECORD", "", ""))
    files[info + "RECORD"] = manifest.getvalue().encode()
    wheel = Path(destination) / f"{PACKAGE}-{TAG}.whl"
    with ZipFile(wheel, "x") as archive:
        for name, data in files.items():
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    return wheel


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-plan", action="store_true")
    mode.add_argument("--wheel-dir", type=Path)
    args = cli.parse_args()
    if args.cpu_plan:
        original = inherited_payload(base_wheel_path())
        require({name: sha256(data).hexdigest() for name, data in original.items()} == base.source_inventory(),
                "Phase 404 module bytes differ from archive inventory")
        print(json.dumps(dict(status="CPU_PLAN", phase=414, retained_modules=34, new_modules=2,
                              inventory=source_inventory(), filter_proof=candidate.cpu_preflight()), sort_keys=True))
        return
    gate = eligibility()
    args.wheel_dir.mkdir(parents=True, exist_ok=False)
    wheel = build(args.wheel_dir)
    print(json.dumps(dict(wheel=wheel.name, sha256=digest(wheel), qualification=gate), sort_keys=True))


if __name__ == "__main__":
    main()
