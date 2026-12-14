"""Build an explicit private Phase 401 subgroup-tile entry from the exact Phase 390 wheel."""

import argparse
import base64
import csv
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import build_phase390_compact_loss_wheel as base
from phase291_320 import phase401_raster_subgroup_liveness as candidate
from qualification_common import HERE, ROOT, digest

DIST = base.DIST
VERSION = "0.5.0.dev404"
PACKAGE = DIST.replace("-", "_") + "-" + VERSION
TAG = base.TAG
REQUIREMENTS = base.REQUIREMENTS
METADATA = base.METADATA.replace(base.VERSION, VERSION).replace(
    "with a private compact-loss entry experiment", "with experimental compact-loss and subgroup-tile opt-in entries",
)
ENTRY = "mlx_gs.prepared_train_subgroup_tiles"
ENTRY_PATH = "prepared_train_subgroup_tiles.py"
SHADER_PATH = "training/subgroup_tiles_experimental.py"
FILES = (*base.FILES, ENTRY_PATH, SHADER_PATH)
BASE_SHA256 = "6fa7a8977aaa3ad05429035eaf1902ff03698c0e254061d59b1af71f1ec3b580"
BASE_WHEEL = (ROOT / "results/phase291-320/phase390-compact-wheel-20261211-101342" /
              f"{base.PACKAGE}-{TAG}.whl")
ENTRY_SOURCE = HERE / "phase291_320/phase404_subgroup_tiles_entry.py"
ENTRY_SHA256 = "7d84f16d75ba15f2b81568db6ebb2c2c7da86461a025838e29776ed7d2b9bae9"
CANDIDATE_SOURCE = HERE / "phase291_320/phase401_raster_subgroup_liveness.py"
CANDIDATE_SHA256 = "c44e79d00cabf831e59cc19076a60d24de0a192d7ea131be4a4deb22fd3ff615"
TILE_SHA256 = "fa1b608ae8f8564058569035fc9491190f05e0f970165f0f4ffa7eace20991ca"
HEADER_SHA256 = "275a0d6905a5f0d71c6983b8ea8c1acb3881d805d6975f2112547a78f8a34375"
GENERATED_PAYLOAD_SHA256 = "b560bfed3e1724c6da429715918468685262d12bbbfde61e7c5cca7d61861219"
PHASE403_PASS_SHA256 = "f3e9a6954a14a45996b90266c2cf722fe9401e93a07f9975832397f5c93b8568"


def require(valid, message):
    if not valid:
        raise ValueError(message)


def added_payload():
    entry = ENTRY_SOURCE.read_bytes()
    require(sha256(entry).hexdigest() == ENTRY_SHA256 and digest(CANDIDATE_SOURCE) == CANDIDATE_SHA256,
            "Frozen Phase 404 adapter or Phase 401 source differs")
    _, shader, _, alpha, factors = candidate.shader_sources()
    header = alpha + factors
    require(sha256(shader.encode("utf-8")).hexdigest() == TILE_SHA256
            and sha256(header.encode("utf-8")).hexdigest() == HEADER_SHA256,
            "The generated Phase 401 text differs from the authenticated shader")
    generated = (f'"""Exact generated Phase 401 candidate tile and header."""\n'
                 f"HEADER = {header!r}\nTILE_SOURCE = {shader!r}\n").encode("utf-8")
    require(sha256(generated).hexdigest() == GENERATED_PAYLOAD_SHA256,
            "Generated installed payload serialization differs")
    return {ENTRY_PATH: entry, SHADER_PATH: generated}


def source_inventory():
    original = base.source_inventory()
    require(set(original) == set(base.FILES) and len(original) == 32 and not set(FILES[-2:]) & original.keys(),
            "Phase 390 installed module inventory differs")
    return {**original, **{name: sha256(data).hexdigest() for name, data in added_payload().items()}}


def base_wheel_path(override=None):
    path = Path(override or os.environ.get("PHASE404_BASE_WHEEL", str(BASE_WHEEL))).resolve(strict=True)
    require(path.name == BASE_WHEEL.name and digest(path) == BASE_SHA256, "Frozen Phase 390 wheel differs")
    return path


def inherited_payload(path):
    info = base.PACKAGE + ".dist-info/"
    with ZipFile(path) as archive:
        names = archive.namelist()
        allowed = {"mlx_gs/" + name for name in base.FILES} | {info + n for n in ("METADATA", "WHEEL", "RECORD")}
        require(len(names) == len(allowed) and set(names) == allowed
                and archive.read(info + "METADATA").decode() == base.METADATA,
                "Phase 390 wheel metadata or member inventory differs")
        return {name: archive.read("mlx_gs/" + name) for name in base.FILES}


def eligibility(report_path, report_sha):
    from phase388_cold_restart import archived_supervisor, authenticated_workers
    import phase403_kitchen_sustained_tiles as sustained

    require(len(report_sha) == 64 and all(c in "0123456789abcdef" for c in report_sha),
            "Supply the independently reviewed Phase 403 supervisor SHA-256")
    require(report_sha == PHASE403_PASS_SHA256, "Phase 403 supervisor is not the approved exact qualification")
    with patch.dict(os.environ, {"PHASE404_P403_REPORT": str(report_path)}):
        report, directory = archived_supervisor("PHASE404_P403_REPORT", report_sha, "403", 6)
    workers = authenticated_workers(report, directory, lambda job: job["workload"] == sustained.WORKLOAD)
    origin = directory.resolve(strict=True)
    require(Path(report["artifacts"]).resolve(strict=True) == origin and len(workers) == 6 and
            all(row["result"]["job"]["shader_sha256"] == TILE_SHA256 and
                Path(row["checkpoint"]["original"]).resolve(strict=True) == origin for row in workers),
            "Phase 403 worker receipts do not bind the original campaign and Phase 401 shader")
    verified = sustained.summarize([row["result"]["result"] for row in workers])
    require(verified == report["matrix"] and all(verified[key] for key in ("exact_gate", "jitter_gate", "cost_gate"))
            and report["lock_events"][-1]["event"] == "owner_closed"
            and report["manifest"]["scripts"][f"phase291_320/{CANDIDATE_SOURCE.name}"] == CANDIDATE_SHA256
            and all(digest(HERE / name) == sha for name, sha in report["manifest"]["scripts"].items()),
            "Phase 403 exactness, cost, jitter, lease or source qualification is incomplete")
    return dict(report_sha256=report_sha, tile_source_sha256=TILE_SHA256, exact_gate=True, jitter_gate=True,
                cost_gate=True, median_paired_ratio=verified["median_paired_ratio"])


def build(destination, report_path, report_sha, base_wheel=None):
    eligibility(report_path, report_sha)
    expected = source_inventory()
    payload = {**inherited_payload(base_wheel_path(base_wheel)), **added_payload()}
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
    cli.add_argument("--base-wheel", type=Path)
    cli.add_argument("--phase403-report", type=Path)
    cli.add_argument("--phase403-report-sha256")
    args = cli.parse_args()
    if args.cpu_plan:
        original = inherited_payload(base_wheel_path(args.base_wheel))
        require({name: sha256(data).hexdigest() for name, data in original.items()} == base.source_inventory(),
                "Phase 390 module bytes differ from archive inventory")
        inventory = source_inventory()
        print(json.dumps(dict(status="CPU_PLAN", phase=404, retained_modules=32, new_modules=2, inventory=inventory,
                              candidate_tile_sha256=TILE_SHA256, candidate_header_sha256=HEADER_SHA256),
                         sort_keys=True))
        return
    if args.phase403_report is None or args.phase403_report_sha256 is None:
        cli.error("--wheel-dir requires verified Phase 403 report and digest")
    eligibility(args.phase403_report, args.phase403_report_sha256)
    args.wheel_dir.mkdir(parents=True, exist_ok=False)
    wheel = build(args.wheel_dir, args.phase403_report, args.phase403_report_sha256, args.base_wheel)
    print(json.dumps(dict(wheel=wheel.name, sha256=digest(wheel), phase403_sha256=args.phase403_report_sha256), sort_keys=True))


if __name__ == "__main__":
    main()
