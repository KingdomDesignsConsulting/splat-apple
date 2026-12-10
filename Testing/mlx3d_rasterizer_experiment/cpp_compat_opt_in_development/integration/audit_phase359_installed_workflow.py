"""Build and qualify the consolidated workflow in an empty offline environment."""
import argparse
import base64
from contextlib import contextmanager
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import audit_phase344_installed_workflow as prior
import audit_phase352_installed_corrected as phase352
from audit_phase339_installed_workflow import require, run
import build_phase359_workflow_wheel as package
from qualification_common import ROOT, digest, write_report

DOC = prior.DOC
PACK = "mlx_gs.pack_prepared_streamed"
EXPORT = "mlx_gs.export_checkpoint_ply"


def verify_archive(wheel):
    info = package.PACKAGE + ".dist-info/"
    with ZipFile(wheel) as archive:
        require(archive.read(info + "WHEEL").decode().splitlines() ==
                ["Wheel-Version: 1.0", "Root-Is-Purelib: true", "Tag: " + package.TAG],
                "Wheel platform metadata differs")
        records = list(csv.reader(StringIO(archive.read(info + "RECORD").decode())))
        members = archive.namelist()
        require(len(members) == len(records) == len(package.FILES) + 3 and
                len({name for name, _, _ in records}) == len(records) and
                {name for name, _, _ in records} == set(members), "Incomplete consolidated wheel RECORD")
        for name, checksum, size in records:
            if name == info + "RECORD":
                require(not checksum and not size, "RECORD must omit its own digest")
            else:
                data = archive.read(name)
                encoded = base64.urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
                require(checksum == "sha256=" + encoded and size == str(len(data)), "RECORD mismatch: " + name)


@contextmanager
def installed(wheel):
    require(sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 13) and
            platform.machine() == "arm64" and platform.mac_ver()[0].split(".")[0] == "26",
            "Phase 359 requires CPython 3.13 on macOS 26 arm64")
    require(wheel.name == f"{package.PACKAGE}-{package.TAG}.whl", "Unexpected consolidated wheel filename")
    verify_archive(wheel)
    with patch.object(prior, "package", package), prior.installed(wheel) as env:
        yield env


def provenance(path, module, required):
    with patch.object(prior, "package", package):
        return prior.verify_origin(path, module, required)


def literal(work, module, args, label, required):
    origin = work / (label + ".origin.json")
    command = [work / "venv/bin/python", "-I", "-m", module, *args]
    result = run(command, work / "consumer", prior.origin_env(origin))
    observed = provenance(origin, module, required)
    require("training/deterministic_shape_keyfix.py" not in observed["project_files"] and
            "renderer/projected_metal.py" not in observed["project_files"] and
            not list((work / "consumer").iterdir()), "CPU command imported native project paths or wrote to consumer cwd")
    return json.loads(result.stdout), observed


def verify_dependencies(work, wheel):
    supported = work / "resolver-dependency-graph"
    supported.mkdir()
    command = [work / "venv/bin/python", "-I", "-m", "pip", "--isolated", "--disable-pip-version-check", "download",
               "--no-index", "--no-cache-dir", "--only-binary=:all:", "--platform", "macosx_26_0_arm64",
               "--implementation", "cp", "--python-version", "3.13", "--find-links", wheel.parent,
               "--find-links", work / "wheels", "--dest", supported, f"{package.DIST}=={package.VERSION}"]
    run(command, work / "consumer", prior.environment())
    pins = prior.read(DOC / "wheels.json")["wheels"]
    expected = {pins[k.split("==")[0]]["filename"]: pins[k.split("==")[0]]["sha256"] for k in package.REQUIREMENTS}
    expected[wheel.name] = digest(wheel)
    found = {file.name: digest(file) for file in supported.iterdir()}
    require(found == expected, "Supported target did not resolve the complete pinned offline wheel graph")
    return expected


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def archive_inventory(storage, spec, index, source=None):
    """Verify frame bytes in order and optionally materialize raw packer inputs."""
    require(len(index) == 32 * len(spec["views"]), "Unexpected packed target count")
    size = spec["size"][0] * spec["size"][1] * 3
    shards = {}
    for low in range(0, len(spec["views"]), 16):
        name = f"targets-{low // 16:03d}.rgb"
        checksum = sha256()
        with (storage / name).open("rb") as shard:
            for i in range(low, min(low + 16, len(spec["views"]))):
                frame = shard.read(size)
                require(len(frame) == size and sha256(frame).digest() == index[i * 32:(i + 1) * 32],
                        "Authenticated packed target differs")
                if source is not None:
                    (source / f"target-{i:03d}.rgb").write_bytes(frame)
                checksum.update(frame)
            require(not shard.read(1), "Extra target shard bytes")
        shards[name] = checksum.hexdigest()
    require({p.name for p in storage.iterdir()} == {"geometry.npz", "manifest.json", "target-index.bin", *shards},
            "Unknown packed storage members")
    return shards


def repack(work, private, case, reference):
    pins, files = reference
    original = files["storage"]
    spec = prior.read(files["descriptor"])
    before = prior.read(original / "manifest.json")
    index = (original / "target-index.bin").read_bytes()
    geometry = (original / "geometry.npz").read_bytes()
    geometry_hash = sha256(geometry).hexdigest()
    require(before["geometry_sha256"] == geometry_hash and
            before["target_index_sha256"] == sha256(index).hexdigest(), "Frozen source geometry or target index differs")
    out = private / ("packed-" + case)
    with TemporaryDirectory(prefix="splat359-raw-", dir=private) as temp:
        source = Path(temp)
        original_shards = archive_inventory(original, spec, index, source)
        (source / "geometry.npz").write_bytes(geometry)
        manifest = source / "source.json"
        views = [dict(view, encoding="rgb8", file=f"target-{i:03d}.rgb", sha256=index[i * 32:(i + 1) * 32].hex())
                 for i, view in enumerate(spec["views"])]
        manifest.write_bytes(canonical(dict(version=1, size=spec["size"], seed=spec["seed"],
                                            sampler_order=spec["sampler_order"], protocol_sha256=spec["protocol_sha256"],
                                            geometry=dict(file="geometry.npz", sha256=geometry_hash), views=views)))
        manifest_sha = digest(manifest)
        packed, observed = literal(work, PACK,
                                   ["--source-dir", source, "--source-manifest", manifest, "--source-manifest-sha256",
                                    manifest_sha, "--backend", phase352.BACKEND, "--out", out], case + "-pack",
                                   ["pack_prepared_streamed.py", "prepared_train_streamed.py", "prepared_train.py",
                                    "preview_checkpoint.py", "training/keyfix_identity.py"])
    storage = out / "prepared"
    require(packed == prior.read(out / "receipt.json") and packed["status"] == "PASS" and
            packed["source_manifest_sha256"] == manifest_sha and packed["backend"] == spec["backend"] and
            packed["descriptor_sha256"] == pins["descriptor"] and packed["prepared_sha256"] == pins["prepared"] and
            packed["checkpoint_identity"] == phase352.BACKEND + ":" + pins["descriptor"] and
            packed["training_views"] == len(views) and packed["source_encodings"] == ["rgb8"] and
            (out / "descriptor.json").read_bytes() == files["descriptor"].read_bytes() and
            (storage / "manifest.json").read_bytes() == (original / "manifest.json").read_bytes() and
            (storage / "geometry.npz").read_bytes() == geometry and (storage / "target-index.bin").read_bytes() == index and
            archive_inventory(storage, spec, index) == original_shards,
            "Installed packer failed exact descriptor and target comparison")
    if case == "kitchen":
        parent = prior.read(DOC / "phase357_streamed_ingestion_readback.json")
        require(packed["target_bytes"] == parent["target_bytes"] == 235008000 and
                packed["source_manifest_sha256"] == parent["source_manifest_sha256"] and
                digest(out / "receipt.json") == parent["portably_packed_receipt_sha256"] and
                original_shards == parent["ordered_shard_sha256"], "Installed pack diverged from Phase 357")
    files = dict(files, descriptor=out / "descriptor.json", storage=storage)
    return (pins, files), dict(receipt=packed, receipt_sha256=digest(out / "receipt.json"), origin=observed,
                                exact_descriptor_and_storage=True)


def verify_export(work, out, descriptor, checkpoint, label):
    from mlx_gs.training import practical_checkpoint as codec
    spec = prior.read(descriptor)
    descriptor_sha = digest(descriptor)
    require(digest(checkpoint) == spec["checkpoint_sha256"], "PLY export input model bytes differ")
    receipt, origin = literal(work, EXPORT, ["--descriptor", descriptor, "--descriptor-sha256", descriptor_sha,
                                               "--checkpoint", checkpoint, "--out", out], label,
                              ["export_checkpoint_ply.py", "preview_checkpoint.py", "training/practical_checkpoint.py"])
    require(receipt == prior.read(out / "receipt.json") and receipt["status"] == "PASS" and
            receipt["checkpoint_sha256"] == spec["checkpoint_sha256"] and receipt["descriptor_sha256"] == descriptor_sha and
            receipt["identity"] == spec["identity"] and {f.name for f in out.iterdir()} == {"model.ply", "receipt.json"},
            "Installed export receipt differs")
    header, arrays = codec.load(checkpoint, spec["identity"])
    payload = (out / "model.ply").read_bytes()
    text, data = payload.split(b"end_header\n", 1)
    fields = ("x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
              "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")
    n = header["population"]
    require(text.decode().splitlines() == ["ply", "format binary_little_endian 1.0", f"element vertex {n}",
                                           *("property float " + key for key in fields)] and len(data) == n * 68 and
            receipt["population"] == n and receipt["step"] == header["steps"] and
            receipt["ply_sha256"] == sha256(payload).hexdigest() and receipt["ply_bytes"] == len(payload),
            "Unexpected installed binary little-endian PLY layout or hashes")
    values = np.frombuffer(data, dtype="<f4").reshape(n, 17)
    slices = {"means": values[:, :3], "sh_coeffs": values[:, 6:9, None].transpose(0, 2, 1),
              "opacities": values[:, 9:10], "scales": values[:, 10:13], "quaternions": values[:, 13:17]}
    require(values[:, 3:6].tobytes() == bytes(n * 12) and
            all(value.tobytes() == arrays["parameter_" + key].tobytes() for key, value in slices.items()),
            "Installed export changed one or more SH0 parameter bits")
    return dict(receipt=receipt, origin=origin, verified_vertex_parameters=5, verified_payload_bytes=len(data))


def audit(private):
    spec = package.profile()
    require(all(digest(DOC / name) == sha for name, sha in spec["baseline_proofs"].items()),
            "Previously published workflow proofs differ")
    private.mkdir(parents=True, exist_ok=False)
    wheel = package.build(private)
    with TemporaryDirectory(prefix="splat359-build-") as temp:
        require(wheel.read_bytes() == package.build(Path(temp)).read_bytes(), "Independent consolidated builds differ")
    references = {case: phase352.fixture(case) for case in ("kitchen", "spill")}
    with installed(wheel) as (work, inventory):
        prior.exercise_observer(work)
        with patch.object(phase352, "package", package):
            controls = phase352.resolver_controls(work, wheel)
            deps = verify_dependencies(work, wheel)
            cases = {}
            for case, reference in references.items():
                packed_ref, proof = repack(work, private, case, reference)
                cases[case] = dict(packer=proof, existing_checkpoint_validation=phase352.check_fixture(work, case, packed_ref))
            negative = phase352.negative_controls(work, references["kitchen"], phase352.RESULTS)
            legacy = prior.v1audit.validate_commands(work / "venv/bin/python", work / "consumer", prior.environment(),
                                                       prior.PREPARED, prior.RESUMED)
            tests = phase352.test_suite(work, spec)
        _, files = references["kitchen"]
        exported = verify_export(work, private / "ply-kitchen", files["preview_descriptor"], files["endpoint"], "kitchen-export")
        require(exported["receipt"]["ply_sha256"] == prior.read(DOC / "phase354_export_ply_readback.json")["real_kitchen"]["ply_sha256"],
                "Installed export differs from the qualified Phase 354 PLY")
    return dict(phase=359, status="PASS", github_commit=spec["github_commit"], source_tree=spec["source_tree"],
                wheel_name=wheel.name, wheel_sha256=digest(wheel), source_inventory=inventory["files"], builds=2,
                platform_targets=controls, offline_resolved_wheels=deps, installed_distributions=inventory["distributions"],
                probe_sha256=digest(prior.PROBE), passed_tests=tests, cases=cases, export=exported,
                negative=negative, legacy=legacy, source_photo_reads=0, development_reads=0, final_reads=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    result = audit(args.private_dir.resolve())
    write_report(args.out, result)
    print("PASS", result["wheel_sha256"], len(result["passed_tests"]), "installed CPU tests")
