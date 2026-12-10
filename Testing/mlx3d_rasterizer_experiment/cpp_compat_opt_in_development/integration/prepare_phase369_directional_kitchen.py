"""Stage and authenticate the two Phase 369 training views and fresh optimizer input."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from qualification_common import HERE, ROOT, digest

sys.path[:0] = [str(ROOT), str(HERE / "phase291_320")]
from audit_phase364_conditioning import SCENES, authenticate
from mlx_gs.prepared_train_streamed import open_prepared, regular_file
from mlx_gs.preview_checkpoint import read_verified
from mlx_gs.training.practical_checkpoint import FIELDS

BACKEND = "deterministic-sh0-directional-mean-v3"
SEED = 36901
VERSION = 4
CENSUS = "a4b1bff25e717903b3a8b43c113b691d46ef574624b400966340749be461a251"
INPUT = SCENES["kitchen"]
FRAME_BYTES = INPUT["size"][0] * INPUT["size"][1] * 3
STAGE = "conditioning_census_input.json"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, obj):
    content = (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()
    with path.open("xb") as stream:
        stream.write(content)
    return sha256(content).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def source_frame(storage, position, frame_hash):
    shard, slot = divmod(position, 16)
    directory = os.open(storage, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        with regular_file(directory, f"targets-{shard:03d}.rgb") as (stream, length):
            check(length == min(16, INPUT["views"] - shard*16)*FRAME_BYTES, "Frozen source shard length differs")
            stream.seek(slot * FRAME_BYTES)
            data = stream.read(FRAME_BYTES)
    finally:
        os.close(directory)
    check(len(data) == FRAME_BYTES and sha256(data).hexdigest() == frame_hash, "Frozen training frame differs")
    return data


def author(args):
    document = HERE / "phase291_320/phase364_conditioning_readback.json"
    survey = json.loads(read_verified(document, CENSUS, 2**20))["scenes"]["kitchen"]
    check(survey["verified_inputs"] == INPUT, "Unexpected Phase 364 Kitchen source")
    conditioned = survey["selected_real_validation_case"]
    column = survey["ordered_camera_columns"].index("selected")
    ordinary = next(i for i, counts in enumerate(survey["ordered_camera_counts"]) if counts[column] == 0)
    positions = [conditioned["view_index"], ordinary]
    check(positions == [49, 0] and survey["ordered_camera_counts"][49][column] == 1 and conditioned["array_row"] == 713,
          "Unexpected deterministic conditioned or ordinary camera")
    geometry, arrays, _, descriptor, staged, index = authenticate(
        INPUT, args.kitchen_descriptor, args.kitchen_storage, args.phase353_checkpoint, args.kitchen_protocol)
    nominated = conditioned["array_row"]
    check(int(arrays["ids"][nominated]) == conditioned["gaussian_id"] == 880 and descriptor["version"] == 3,
          "Unexpected retained nominated row")
    fields = {name: np.ascontiguousarray(arrays["parameter_"+name]) for name in FIELDS}
    fields.update({key: np.ascontiguousarray(geometry[key][positions]) for key in ("W2C","intrinsics")})
    out = args.stage_root
    out.mkdir(mode=0o700)
    source = out / "source"
    source.mkdir(mode=0o700)
    geom_path = source / "geometry.npz"
    np.savez(geom_path, **fields)
    geometry_sha = digest(geom_path)
    views, rows = [], []
    for position in positions:
        base = descriptor["views"][position]
        check(base["role"] == staged[position]["role"] == "train", "Expected a staged training role")
        frame_sha = index[32*position:32*(position+1)].hex()
        filename = f"{base['id']}.rgb"
        raw = source_frame(args.kitchen_storage, position, frame_sha)
        (source / filename).write_bytes(raw)
        views.append(dict(**base, encoding="rgb8", file=filename, sha256=frame_sha))
        rows.append(dict(**base, original_view_index=position, original_image_metadata=staged[position],
                         prepared_input_rgb_sha256=frame_sha, parent_store_shard=position//16, parent_store_slot=position%16,
                         initial_selected_count=survey["ordered_camera_counts"][position][column]))
    check(rows[0]["prepared_input_rgb_sha256"] == conditioned["authenticated_target_frame"]["sha256"],
          "Conditioned target index differs")
    protocol = dict(phase=369, version=1, scope="fresh-optimizer two-view directional mean replay",
                    seed=SEED, source_training_step=INPUT["step"], source_checkpoint_sha256=INPUT["checkpoint"],
                    source_descriptor_sha256=INPUT["descriptor"], source_storage_manifest_sha256=INPUT["storage"],
                    source_geometry_sha256=INPUT["geometry"], source_census_sha256=CENSUS,
                    optimizer_initialization="fresh zero-state Adam; original moments and RNG excluded",
                    population_identity_initialization="fresh row ordinals; original stable IDs retained as provenance",
                    initial_parameter_sha256={name: sha256(fields[name].tobytes()).hexdigest() for name in FIELDS},
                    geometry_sha256=geometry_sha, initial_population=4096, sampler_order=[0,1],
                    initial_conditioned=dict(array_row=nominated, old_stable_id=880, fresh_stable_id=nominated),
                    ordered_source=rows, source_photo_reads=0, development_reads=0, final_reads=0)
    protocol_sha = write(out / "protocol.json", protocol)
    manifest = dict(version=1, size=INPUT["size"], seed=SEED, sampler_order=[0,1], protocol_sha256=protocol_sha,
                    geometry=dict(file=geom_path.name,sha256=geometry_sha), views=views)
    manifest_sha = write(out / "source.json",manifest)
    stage_sha = write(out / STAGE, dict(status="PASS", protocol_sha256=protocol_sha, source_manifest_sha256=manifest_sha,
                                      geometry_sha256=geometry_sha, source_target_frames=2,
                                      source_target_bytes=FRAME_BYTES*2, initial_parameter_sha256=protocol["initial_parameter_sha256"]))
    print(stage_sha)


def invoke(module, *args, check_success=True):
    child = subprocess.run([sys.executable,"-E","-m",module,*map(str,args)], cwd=ROOT,
                           capture_output=True,text=True,check=check_success,timeout=120)
    return child


def pack(args):
    stage_root = args.stage_root
    stage = json.loads(read_verified(stage_root / STAGE,args.stage_sha256,16_384))
    manifest = json.loads(read_verified(stage_root / "source.json",stage["source_manifest_sha256"],32_768))
    proto = json.loads(read_verified(stage_root / "protocol.json",stage["protocol_sha256"],32_768))
    check(stage["status"] == "PASS" and stage["source_target_frames"] == 2 and
          manifest["protocol_sha256"] == stage["protocol_sha256"] and manifest["geometry"]["sha256"] == stage["geometry_sha256"] and
          proto["source_census_sha256"] == CENSUS and proto["seed"] == manifest["seed"] == SEED and
          [row["original_view_index"] for row in proto["ordered_source"]] == [49,0], "Staged Phase 369 source differs")
    out = args.packed
    run = invoke("mlx_gs.pack_prepared_streamed","--source-dir",stage_root/"source","--source-manifest",stage_root/"source.json",
                 "--source-manifest-sha256",stage["source_manifest_sha256"],"--backend",BACKEND,"--out",out)
    receipt = json.loads(run.stdout)
    descriptor = out/"descriptor.json"
    storage = out/"prepared"
    raw = receipt["descriptor_sha256"]
    identity = f"{BACKEND}:{raw}"
    check(receipt == read(out/"receipt.json") and receipt["descriptor_version"] == VERSION and receipt["backend"] == BACKEND and
          receipt["checkpoint_identity"] == identity and receipt["training_views"] == 2 and receipt["size"] == INPUT["size"] and
          receipt["population"] == 4096 and receipt["protocol_sha256"] == manifest["protocol_sha256"] and
          receipt["geometry_sha256"] == stage["geometry_sha256"] and receipt["target_bytes"] == FRAME_BYTES*2,
          "Ordinary packer receipt differs")
    common = ["--descriptor",descriptor,"--descriptor-sha256",raw,"--prepared",storage,"--validate-only"]
    validation = json.loads(invoke("mlx_gs.prepared_train_streamed",*common).stdout)
    check(validation["status"] == "PASS" and validation["identity"] == identity and validation["version"] == VERSION and
          validation["training_descriptor_sha256"] == raw and validation["target_validation"] == "all_views" and
          validation["training_views"] == 2 and validation["start_step"] == 0, "Ordinary CPU validation differs")
    with open_prepared(descriptor,raw,storage) as (spec,arrays):
        check(spec["sampler_order"] == [0,1] and spec["views"] == [dict(id=v["id"],role=v["role"]) for v in manifest["views"]],
              "Packed descriptor view identity or order differs")
        check({name:sha256(arrays[name].tobytes()).hexdigest() for name in FIELDS} == proto["initial_parameter_sha256"] and
              all(sha256(arrays["targets"][i].tobytes()).hexdigest() == view["sha256"] for i,view in enumerate(manifest["views"])),
              "Initial parameters or ordered target RGB differ")
        camera_checks = {key:sha256(arrays[key].tobytes()).hexdigest() for key in ("W2C","intrinsics")}
    old_checkpoint = args.phase353_checkpoint
    invoke_error = invoke("mlx_gs.prepared_train_streamed",*common,"--resume",old_checkpoint,"--resume-sha256",
                          INPUT["checkpoint"],check_success=False)
    check(invoke_error.returncode != 0 and "identity" in invoke_error.stderr.lower() and not invoke_error.stdout.strip(),
          "Source v3 checkpoint unexpectedly accepted or failed for wrong reason")
    report = dict(phase=369,status="PASS",fixture_scope=proto["scope"],descriptor_version=VERSION,backend=BACKEND,
                  descriptor_sha256=raw,prepared_sha256=receipt["prepared_sha256"],geometry_sha256=stage["geometry_sha256"],
                  target_index_sha256=receipt["target_index_sha256"],size=INPUT["size"],identity=identity,
                  source_stage_sha256=args.stage_sha256,source_proof=proto,source_manifest_sha256=stage["source_manifest_sha256"],
                  protocol_sha256=receipt["protocol_sha256"],pack_receipt_sha256=digest(out/"receipt.json"),
                  initial_camera_array_sha256=camera_checks,ordinary_cpu_validation=validation,
                  source_v3_checkpoint_rejected=True)
    print(write(args.out,report))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command",required=True)
    source = commands.add_parser("stage")
    for flag in ("stage-root","kitchen-descriptor","kitchen-storage","kitchen-protocol","phase353-checkpoint"):
        source.add_argument("--"+flag,type=Path,required=True)
    fixture = commands.add_parser("pack")
    for flag in ("stage-root","packed","phase353-checkpoint","out"):
        fixture.add_argument("--"+flag,type=Path,required=True)
    fixture.add_argument("--stage-sha256",required=True)
    args = cli.parse_args()
    (author if args.command=="stage" else pack)(args)
