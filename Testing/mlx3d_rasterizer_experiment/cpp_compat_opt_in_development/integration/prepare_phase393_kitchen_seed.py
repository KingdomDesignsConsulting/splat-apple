"""Bind the native Phase 331 seed 20403 to the frozen 640×480 Kitchen target files."""

import argparse
from ctypes import CDLL, c_char_p, c_int, c_uint32, get_errno
from errno import ENOTSUP, EXDEV
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from shutil import copyfile
import stat
from tempfile import TemporaryDirectory

import numpy as np

import preflight_phase392_kitchen_dev_quality as prior
from prepare_phase341_kitchen_streamed import estimate_initial
from prepare_phase392_kitchen_dev_quality import canonical, inputs as development_inputs, sync_dir, write
from qualification_common import digest
from run_phase296_camera_order import SHUFFLED, schedule, schedule_digest
from mlx_gs import prepared_train, preview_checkpoint as preview
from mlx_gs.prepared_train_streamed import open_prepared
from mlx_gs.training.practical_checkpoint import FIELDS, load as load_checkpoint

SEED = 20403
COUNT = 255
FRAME_BYTES = 640*480*3
SHARDS = tuple(f"targets-{index:03d}.rgb" for index in range(16))
TARGET_MEMBERS = ("target-index.bin", *SHARDS)
P331_NATIVE = "7f9f5e1b8b82894a7b7d352fbc6f4c653fc196406f03ddd058976af216d738df"
P331_READBACK = "b87769f88928baa348bf01bb9468d56cbf007e64e02a5515a8ae959b534381fb"
P331_WORKER = "2db39e2c565b9d7da0bc49bb77f419c0fb222f41f750b9311232497c86525228"
SAMPLER = "b7ec3dd91c10e0d8a20538c5c7b18eb19ee58e17e1775206f7fac288a669b0e7"
BASE_STORE = "058ee0ed729c53efb467ffa0e2eafc35dce89f208d0984edde3a9123c8718f53"
DEV_RECEIPT = "61ec5441a5f526886a0624a6a7a39cf9c276edaa5975999a784efbf499b35f92"
CANDIDATE = "f5c14dbbb4441d61a94a45f299f93ecb476411643926444dd37fe60bd6af3531"
POLICY = "393a820de78f8822598362cd7b34159f56804aa7cf868a20c3a5d17e9374f699"
DEFAULT_PHASE331 = prior.RESULTS/"phase331-kitchen-inputs-20261209-131213"
DEFAULT_P331_REPORT = prior.RESULTS/"phase331-kitchen-three-arm-20261209-131249.json"
DEFAULT_DESCRIPTOR = prior.RESULTS/"phase376-directional-full-budget-fixture-20261209-180126/descriptor.json"
DEFAULT_PREPARED = prior.RESULTS/"phase341-streamed-kitchen-20261209-163521/prepared"
DEFAULT_COMPANION = prior.RESULTS/"phase392-kitchen-companion-20261211-202601"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def native_sampler(report_path):
    source = prior.read(prior.DOC/"phase331_kitchen_three_arm_readback.json", P331_READBACK)
    report = json.loads(preview.read_verified(report_path, P331_NATIVE, 32*2**20),
                        object_pairs_hook=preview.unique_object)
    check(source["report_sha256"] == P331_NATIVE and source["fresh_workers"] == 9 and
          report["phase"] == "331" and report["status"] == "PASS" and report["reused"] == 0 and
          len(report["workers"]) == report["executed_verified"] == 9, "Frozen Phase 331 native report differs")
    proof, = (row for row in source["workers"] if (row["seed"], row["mode"]) == (SEED, "derivative-shuffle"))
    cell, = (row for row in report["workers"]
             if (row["result"]["job"]["seed"], row["result"]["job"]["mode"]) == (SEED, "derivative-shuffle"))
    name = cell["name"]
    check(Path(name).name == name and proof["worker_sha256"] == cell["checkpoint"]["report_sha"] == P331_WORKER and
          proof["continuation_pass"] and proof["confirmed_tensor_count"] == 19 and
          cell["result"]["status"] == "PASS" and cell["result"]["job"]["gpu_ceiling"] == 35,
          "Unqualified Phase 331 seed-20403 cell")
    artifacts = report_path.with_name(report_path.stem+"_artifacts")
    worker = prior.read(artifacts/(name+".json"), P331_WORKER)
    marker = prior.read(artifacts/(name+".checkpoint.json"), proof["marker_sha256"])
    gate = marker["gate"]
    admissions = [row["utilization_pct"] for row in gate["confirmations"]]
    check(worker == cell["result"] and marker == cell["checkpoint"] and
          marker["manifest"] == report["manifest"] and marker["job"] == worker["job"] and
          marker["returncode"] == 0 and marker["free_memory_pct"] == proof["admitted_free_pct"] >= 20 and
          len(admissions) == 2 and admissions == proof["admitted_gpu_pct"] and all(0 <= n <= 35 for n in admissions) and
          digest(artifacts/(name+".log")) == proof["log_sha256"] == marker["log_sha"],
          "Archived seed-20403 admission or result bytes differ")
    sampler = worker["result"]["sampler"]
    values = sampler["indices"]
    check(values == schedule(np, list(range(COUNT)), SHUFFLED, SEED) and
          schedule_digest(values) == sampler["indices_sha256"] == SAMPLER and
          values[90] == 90 and sorted(values) == list(range(COUNT)), "Seed-20403 constrained shuffle differs")
    checkpoint_path = artifacts/(name+".private.splat")
    checkpoint_sha = proof["checkpoint_sha256"]
    check(digest(checkpoint_path) == checkpoint_sha == worker["result"]["checkpoint_sha256"],
          "Archived Phase 331 checkpoint bytes differ")
    header, tensors = load_checkpoint(checkpoint_path, worker["result"]["identity"])
    check(header["steps"] == 600 and header["runtime"]["seed"] == SEED and
          header["runtime"]["sampler_order"] == values and len(tensors) == 19,
          "Archived Phase 331 checkpoint runtime differs")
    return values, worker["result"]["prepared_arrays_sha256"], checkpoint_sha


def target_identity(original, rebound=None):
    """Check target index/shard identity by stat, without reading the frame contents."""
    sizes = (32*COUNT, *([16*FRAME_BYTES]*15), 15*FRAME_BYTES)
    for member, size in zip(TARGET_MEMBERS, sizes, strict=True):
        source = (original/member).stat(follow_symlinks=False)
        check(stat.S_ISREG(source.st_mode) and source.st_size == size, "Phase 341 target member differs")
        if rebound is not None:
            target = (rebound/member).stat(follow_symlinks=False)
            check(stat.S_ISREG(target.st_mode) and target.st_size == size and
                  (source.st_dev, source.st_ino) != (target.st_dev, target.st_ino),
                  "Rebound target member is missing an independent inode")


def materialize_targets(original, store):
    """Clone files on APFS and copy only when clonefile is unavailable for the layout."""
    clone = CDLL(None, use_errno=True).clonefile
    clone.argtypes = [c_char_p, c_char_p, c_uint32]
    clone.restype = c_int
    cloned, copied, copied_frames = 0, 0, 0
    for member in TARGET_MEMBERS:
        source, target = original/member, store/member
        if clone(os.fsencode(source), os.fsencode(target), 0x0001) == 0:  # CLONE_NOFOLLOW
            cloned += 1
            continue
        error = get_errno()
        if error not in (ENOTSUP, EXDEV):
            raise OSError(error, os.strerror(error), target)
        copyfile(source, target, follow_symlinks=False)
        with target.open("rb") as stream:
            os.fsync(stream.fileno())
        copied += 1
        if member in SHARDS:
            copied_frames += target.stat().st_size//FRAME_BYTES
    return cloned, copied, copied_frames


def bind(phase331, report, descriptor, prepared, companion):
    p331 = prior.read(prior.DOC/"phase331_kitchen_preflight_readback.json", prior.P331)
    p341 = prior.read(prior.DOC/"phase341_streamed_fixture_readback.json", prior.P341)
    initial = p331["verified_seed_bundles"][str(SEED)]
    inputset = prior.read(phase331/"receipt.json", p331["inputset_sha256"])
    protocol = prior.read(phase331/"protocol.json", p331["protocol_sha256"])
    check(inputset["bundles"][str(SEED)] == initial and inputset["final_reads"] == 0 and
          inputset["protocol_sha256"] == p341["protocol_sha256"] == p331["protocol_sha256"] and
          inputset["map_receipt_sha256"] == p341["map_receipt_sha256"] == p331["map_receipt_sha256"] and
          protocol["development_receipt_sha256"] == p331["development_receipt_sha256"],
          "Seed-20403 train-only map, protocol or initialization receipt differs")
    order, worker_init, original_checkpoint = native_sampler(report)
    check(worker_init == initial["initial_state_sha256"], "Native seed-20403 run used different initialization bytes")
    seed2 = phase331/"seed-20402"
    seed3 = phase331/"seed-20403"
    readback2 = prior.read(seed2/"receipt.json", p331["verified_seed_bundles"]["20402"]["receipt_sha256"])
    readback3 = prior.read(seed3/"receipt.json", initial["receipt_sha256"])
    for key in ("center", "radius", "camera_order", "role_order", "protocol_sha256"):
        check(readback3[key] == readback2[key], "Seed-20403 world frame differs")
    check(readback3["seed"] == SEED and readback3["train"] == COUNT and readback3["dev"] == 12 and
          readback3["final_reads"] == 0 and readback3["selected"] == 4096 and
          readback3["role_order"] == ["train"]*COUNT+["dev"]*12, "Phase 331 seed-20403 role order differs")

    companion_receipt, dev = development_inputs(companion, DEV_RECEIPT)
    check(companion_receipt["descriptor_sha256"] == prior.V4 and companion_receipt["prepared_sha256"] == BASE_STORE and
          companion_receipt["protocol_sha256"] == p331["protocol_sha256"] and
          companion_receipt["final_image_reads"] == 0, "Approved development companion uses a different world frame")
    raw = preview.read_verified(seed3/"initial_state.npz", initial["initial_state_sha256"], 8*2**20)
    old = preview.read_verified(seed2/"initial_state.npz", p331["verified_seed_bundles"]["20402"]["initial_state_sha256"],
                                8*2**20)
    old_manifest = prior.read(prepared/"manifest.json", BASE_STORE)
    target_identity(prepared)
    with (np.load(BytesIO(raw), allow_pickle=False) as new,
          np.load(BytesIO(old), allow_pickle=False) as reference,
          open_prepared(descriptor, prior.V4, prepared) as (spec, arrays)):
        geometry = {key: new[key] for key in FIELDS}
        difference = [key for key in FIELDS if new[key].tobytes() != reference[key].tobytes()]
        check(difference == ["means", "sh_coeffs"] and
              new["landmark_ids"].tobytes() != reference["landmark_ids"].tobytes() and
              new["W2C"].tobytes() == reference["W2C"].tobytes() and
              new["intrinsics"].tobytes() == reference["intrinsics"].tobytes() and
              new["W2C"][:COUNT].tobytes() == arrays["W2C"].tobytes() and
              all(reference[key].tobytes() == arrays[key].tobytes() for key in FIELDS) and
              np.array([row["w2c"] for row in dev["views"]], dtype=np.float32).tobytes() == new["W2C"][COUNT:].tobytes() and
              np.array([row["intrinsics"] for row in dev["views"]], dtype=np.float64).tobytes() ==
              np.repeat(arrays["intrinsics"][:1],12,axis=0).tobytes() and
              spec["size"] == list(prior.SIZE) and spec["seed"] == 20402 and order != spec["sampler_order"] and
              spec["views"] == [dict(id=f"train-{index:04d}", role="train") for index in range(COUNT)] and
              old_manifest["geometry_sha256"] == p341["geometry_sha256"] and
              old_manifest["target_index_sha256"] == p341["target_index_sha256"], "Seed swap moved cameras or targets")
        geometry.update(W2C=arrays["W2C"].copy(), intrinsics=arrays["intrinsics"].copy())
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        projection = estimate_initial(geometry)
    check(projection["views"] == COUNT and projection["max_padded_interactions"] <= 2_000_000 and
          projection["padded_views_over_cap"] == 0, "Seed-20403 initial footprint exceeds the 2M interaction cap")

    payload = BytesIO()
    np.savez(payload, **geometry)
    body = payload.getvalue()
    geom_sha = sha256(body).hexdigest()
    new_manifest = canonical(dict(old_manifest, geometry_sha256=geom_sha))
    new_store = sha256(new_manifest).hexdigest()
    new_descriptor = dict(spec, prepared_sha256=new_store, seed=SEED, sampler_order=order)
    prepared_train.validate_descriptor(new_descriptor, streamed=True)
    check(sha256(canonical(prepared_train.POLICY)).hexdigest() == POLICY, "Prepared population policy changed")
    descriptor_wire = canonical(new_descriptor)
    receipt = dict(phase=393, status="PASS", scene="Kitchen", seed=SEED, training_views=COUNT, development_views=12,
                   size=list(prior.SIZE), descriptor_sha256=sha256(descriptor_wire).hexdigest(),
                   prepared_sha256=new_store, geometry_sha256=geom_sha, sampler_sha256=SAMPLER,
                   source_descriptor_sha256=prior.V4, source_prepared_sha256=BASE_STORE,
                   protocol_sha256=spec["protocol_sha256"], target_index_sha256=old_manifest["target_index_sha256"],
                   unchanged_train_camera_sha256=sha256(geometry["W2C"].tobytes()).hexdigest(),
                   unchanged_train_intrinsics_sha256=sha256(geometry["intrinsics"].tobytes()).hexdigest(),
                   development_companion_sha256=DEV_RECEIPT,
                   development_manifest_sha256=companion_receipt["development_manifest_sha256"],
                   normalized_dev_w2c_sha256=companion_receipt["normalized_dev_w2c_sha256"],
                   normalized_dev_intrinsics_sha256=companion_receipt["normalized_dev_intrinsics_sha256"],
                   phase331_worker_sha256=P331_WORKER, phase331_report_sha256=P331_NATIVE,
                   phase331_native_checkpoint_sha256=original_checkpoint,
                   phase331_seed_input_sha256=initial["initial_state_sha256"],
                   compact_loss_candidate_sha256=CANDIDATE, population_policy_sha256=POLICY,
                   changed_parameter_fields=difference, original_image_reads=0, training_target_reads=0,
                   development_image_reads=0, final_image_reads=0, expected_initial_footprint=projection)
    return descriptor_wire, new_manifest, body, receipt


def assemble(fixture, out):
    if os.path.lexists(out):
        raise FileExistsError(out)
    descriptor, manifest, geometry, receipt = bind(*fixture)
    source = fixture[3]
    with TemporaryDirectory(prefix=".phase393-kitchen-", dir=out.parent) as scratch:
        staged = Path(scratch)/"fixture"
        staged.mkdir(mode=0o700)
        store = staged/"prepared"
        store.mkdir(mode=0o700)
        cloned, copied, copied_frames = materialize_targets(source, store)
        target_identity(source, store)
        check(write(staged/"descriptor.json", descriptor) == receipt["descriptor_sha256"] and
              write(store/"manifest.json", manifest) == receipt["prepared_sha256"] and
              write(store/"geometry.npz", geometry) == receipt["geometry_sha256"], "Seed fixture write differs")
        with open_prepared(staged/"descriptor.json", receipt["descriptor_sha256"], store) as (_, arrays):
            arrays["targets"].validate_all()
        status = dict(receipt, target_members_cloned=cloned, target_members_copied=copied,
                      target_members_independent_inodes=len(TARGET_MEMBERS),
                      prepared_target_validation_reads=COUNT, prepared_target_source_copy_reads=copied_frames)
        receipt_wire = canonical(status)
        receipt_sha = write(staged/"receipt.json", receipt_wire)
        inputs(staged, receipt_sha, source)
        sync_dir(store)
        sync_dir(staged)
        out.mkdir(mode=0o700, exist_ok=False)
        try:
            os.rename(staged, out)
        except OSError:
            out.rmdir()
            raise
        sync_dir(out.parent)
    return dict(status, receipt_sha256=receipt_sha)


def inputs(folder, expected_receipt_sha256, original=DEFAULT_PREPARED):
    """Read the seed geometry and authenticate metadata; target pixels stay unopened."""
    folder = Path(folder)
    receipt = prior.read(folder/"receipt.json", expected_receipt_sha256)
    path, store = folder/"descriptor.json", folder/"prepared"
    manifest = prior.read(store/"manifest.json", receipt["prepared_sha256"])
    baseline = prior.read(Path(original)/"manifest.json", BASE_STORE)
    target_identity(Path(original), store)
    with open_prepared(path, receipt["descriptor_sha256"], store) as (spec, arrays):
        check(receipt["phase"] == 393 and receipt["status"] == "PASS" and receipt["scene"] == "Kitchen" and
              receipt["seed"] == spec["seed"] == SEED and spec["version"] == 4 and
              receipt["sampler_sha256"] == schedule_digest(spec["sampler_order"]) == SAMPLER and
              receipt["prepared_sha256"] == spec["prepared_sha256"] and
              receipt["protocol_sha256"] == spec["protocol_sha256"] and receipt["source_descriptor_sha256"] == prior.V4 and
              receipt["source_prepared_sha256"] == BASE_STORE and receipt["development_companion_sha256"] == DEV_RECEIPT and
              receipt["phase331_worker_sha256"] == P331_WORKER and receipt["phase331_report_sha256"] == P331_NATIVE and
              receipt["compact_loss_candidate_sha256"] == CANDIDATE and receipt["population_policy_sha256"] == POLICY and
              receipt["target_members_cloned"]+receipt["target_members_copied"] ==
              receipt["target_members_independent_inodes"] == len(TARGET_MEMBERS) and
              receipt["prepared_target_validation_reads"] == COUNT and
              0 <= receipt["prepared_target_source_copy_reads"] <= COUNT and arrays["means"].shape == (4096, 3) and
              receipt["geometry_sha256"] == manifest["geometry_sha256"] and
              manifest == dict(baseline, geometry_sha256=receipt["geometry_sha256"]) and
              receipt["target_index_sha256"] == manifest["target_index_sha256"] and
              receipt["original_image_reads"] == receipt["training_target_reads"] ==
              receipt["development_image_reads"] == receipt["final_image_reads"] == 0 and
              sha256(arrays["W2C"].tobytes()).hexdigest() == receipt["unchanged_train_camera_sha256"] and
              sha256(arrays["intrinsics"].tobytes()).hexdigest() == receipt["unchanged_train_intrinsics_sha256"],
              "Prepared Phase 393 seed fixture or target metadata differs")
    return path, store, spec, receipt


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase331", type=Path, default=DEFAULT_PHASE331)
    cli.add_argument("--phase331-report", type=Path, default=DEFAULT_P331_REPORT)
    cli.add_argument("--descriptor", type=Path, default=DEFAULT_DESCRIPTOR)
    cli.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED)
    cli.add_argument("--companion", type=Path, default=DEFAULT_COMPANION)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--out", type=Path)
    args = cli.parse_args()
    fixture = args.phase331, args.phase331_report, args.descriptor, args.prepared, args.companion
    if args.preflight:
        _, _, _, result = bind(*fixture)
    else:
        result = assemble(fixture, args.out)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
