"""Rebuild Room targets from the registered training split and reproduce the v4 warm start."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import prepare_phase358_room_reliability as room
import prepare_phase380_directional_room as directional
from phase463_pose import verify_poses
from qualification_common import HERE, digest

MAP = "phase326-room-20261209-203629"
READBACK = "1a0f9c4290270700915e756f71347e2a157efea8ff2275b7ab7aca628e30a9b1"
FIXTURE = "38325de41e2c154e3833f0aa64d4d443aa90f9fdafe09523fa9e8a8ffb823454"
ORDER = "8df7ac963b2d3bdc4ea914e79e421fe0664d3acd22f4897a15813b3e0cd4301c"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def identity(value):
    return sha256(room.canonical(value)).hexdigest()


def inputs_in_order(names, hashes):
    check(len(set(names)) == len(names) == 251 and all(Path(n).name == n for n in names)
          and identity([hashes[n] for n in names]) == ORDER, "Registered training order differs")


def validate_store(folder, descriptor, manifest, geometry, index, shards):
    files = {"descriptor.json": descriptor, "prepared/manifest.json": manifest,
             "prepared/geometry.npz": geometry, "prepared/target-index.bin": index,
             **{"prepared/" + name: value for name, value in shards.items()}}
    for name, pin in files.items():
        room.read_verified(folder / name, pin, 16 * room.FRAME_BYTES)


def negatives(folder, registered, fresh):
    rejected = []

    def reject(label, operation, *args):
        try:
            operation(*args)
        except ValueError:
            rejected.append(label)
            return
        raise AssertionError("Accepted mutation: " + label)

    names = [str(n) for n in range(251)]
    reject("unregistered", inputs_in_order, names[:-1], {})
    reject("source_order", inputs_in_order, names, dict.fromkeys(names, "0" * 64))
    # Flip one bit on isolated copies only. No changes to either prepared store.
    with TemporaryDirectory(dir=folder) as scratch:
        for name, expected in [
            ("receipt.json", FIXTURE), ("descriptor.json", fresh["descriptor_sha256"]),
            ("prepared/geometry.npz", fresh["geometry_sha256"]),
            ("prepared/target-index.bin", fresh["target_index_sha256"]),
            ("prepared/targets-000.rgb", registered["ordered_shard_sha256"]["targets-000.rgb"]),
        ]:
            data = bytearray(room.read_verified(folder / "directional" / name, expected, 16 * room.FRAME_BYTES))
            data[-1] ^= 1
            target = Path(scratch) / Path(name).name
            target.write_bytes(data)
            reject(name, room.read_verified, target, expected, len(data))
    return rejected


def prepare(root, out):
    documents = HERE / "phase291_320"
    baseline = room.record(documents / "phase358_room_cpu_readback.json", READBACK)
    fixture = room.record(documents / "phase380_directional_fixture_readback.json", FIXTURE)
    for module, pin in [(room, "7c7dab38ab64b6e69afea16081bb4f3e71ca665e65750f7ef10a9ecbe9924bb3"),
                        (directional, "ebe816be8d2f7cd56460c71d21b3798e37e1ff254400332af072d1ed1f1ae591")]:
        check(digest(Path(module.__file__)) == pin, "Historical preparer changed")
    map_run = root / MAP
    check(out.parent.resolve(strict=True) == root and not out.is_symlink(),
          "Use a fresh direct child of the private results directory")
    out.mkdir(mode=0o700)
    out = out.resolve(strict=True)
    check((map_run / "train_images").resolve(strict=True) == map_run / "train_images",
          "Linked training directory")
    pose = verify_poses(map_run)
    check(isinstance(pose, dict) and pose.get("status") == "PASS", "Pose verification failed")
    original = room.source_frames
    reads = []

    def registered_only(run, names, hashes, directory):
        check(run == map_run and not reads, "Unexpected source batch")
        inputs_in_order(names, hashes)
        verify = room.read_verified

        def read(path, expected, limit):
            n = names[len(reads)]
            check(path == run / "train_images" / n and expected == hashes[n], "Unexpected image request")
            data = verify(path, expected, limit)
            reads.append(expected)
            return data

        with patch.object(room, "read_verified", read):
            return original(run, names, hashes, directory)

    with patch.object(room, "source_frames", registered_only):
        registered = room.prepare(map_run, out / "registered")
    check(identity(reads) == ORDER and room.canonical(registered) == room.canonical(baseline),
          "Rebuilt preparation differs from Phase 358")
    packed = out / "registered" / "packed"
    target_index = baseline["target_index_sha256"]
    shards = baseline["ordered_shard_sha256"]
    validate_store(packed, baseline["corrected_descriptor_sha256"], baseline["storage_manifest_sha256"],
                   baseline["geometry_sha256"], target_index, shards)
    dest = out / "directional"
    with patch.object(directional, "ORIGINAL", packed), redirect_stdout(StringIO()):
        directional.prepare(root, dest)
    fresh = room.record(dest / "receipt.json", FIXTURE)
    check(fresh == fixture and fresh["target_index_sha256"] == target_index, "Directional receipt differs")
    validate_store(dest, fresh["descriptor_sha256"], fresh["prepared_sha256"],
                   fresh["geometry_sha256"], target_index, shards)
    for name, pin in baseline["map_provenance"].items():
        check(digest(map_run / "sparse/0" / name) == pin, "Source map changed")
    report = dict(phase=461, status="PASS", registered_training_views=len(reads), staged_train_reads=len(reads),
                  omitted_train_reads=0, development_reads=0, final_reads=0, training_updates=0,
                  original_room_quality_gate=baseline["original_room_quality_gate"],
                  source_order_sha256=ORDER, pose=pose, pose_sha256=identity(pose), phase358_sha256=READBACK,
                  registered_descriptor_sha256=baseline["corrected_descriptor_sha256"],
                  registered_prepared_sha256=baseline["storage_manifest_sha256"],
                  phase380_receipt_sha256=FIXTURE, descriptor_sha256=fresh["descriptor_sha256"],
                  prepared_sha256=fresh["prepared_sha256"], target_index_sha256=target_index,
                  geometry_sha256=fresh["geometry_sha256"], stage121_model_sha256=fresh["stage121_model_sha256"],
                  optimizer_and_lineage="fresh", target_bytes=baseline["target_bytes"],
                  target_shards=len(shards), rejected_mutations=negatives(out, baseline, fresh))
    return room.save(out / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    print(prepare(args.root.resolve(strict=True), args.out))
