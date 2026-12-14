"""Two gated CPU passes on the first repaired Room reconstruction."""
import argparse
from contextlib import closing
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

THREADS = ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")
os.environ.update(dict.fromkeys(THREADS, "1"))
import numpy as np

import audit_phase396_room_rank300_map_support as geometry
import localize_phase391_room_dev as primary
import localize_phase391b_room_dev as fallback
import localize_phase396_room_rank194 as carrier

# Phase 326 sets three on import. NumPy was loaded first under the single-thread request.
os.environ.update(dict.fromkeys(THREADS, "1"))
legacy, identify, read, require = primary.legacy, primary.identify, primary.read, primary.require
pycolmap, digest = primary.pycolmap, primary.digest
DOC = Path(__file__).resolve().parent
AUDIT = "9ecfdd86a7cf34e3b48d907fbf77bfc9821dc166f88c4d8d34bdd3a01ee94be3"
PINS = {
    primary: fallback.PARENT_SOURCE_SHA,
    legacy: primary.LEGACY_SHA,
    fallback: "02bc3d30494017ebd10af7fb07fc632222a20d05870eeab54887f4ab0dbc2c2b",
    geometry: "696d106224e93d682fac90010012ad0a06d89c06beb1d0a43f09cf6fff9d11f5",
    carrier: "260992ea9ba1c90ffd132d8a09f61be002580b4d702b7cdfecdd6290c4b71c7a",
    carrier.earlier: carrier.PARENT_SOURCE_SHA,
}


def inputs(root, wheel):
    for module, pin in PINS.items():
        identify(Path(module.__file__), pin)
    identify(wheel, legacy.WHEEL_SHA)
    require(sys.version_info[:2] == (3, 11) and pycolmap.__version__ == "3.13.0" and np.__version__ == "2.4.6",
            "Use the original localizer environment")
    binary = Path(pycolmap._core.__file__)
    with ZipFile(wheel) as archive:
        identify(binary, sha256(archive.read("pycolmap/" + binary.name)).hexdigest())
    original = root / "phase326-room-20261209-203629"
    _, frozen, roles, positions, _, _, evidence = primary.frozen_inputs(original, DOC / "phase325_room_metadata_split.json")
    audit = root / "phase475g-audit-20261214-183847.json"
    identify(audit, AUDIT)
    control = read(audit)
    candidate = control["candidate"]
    database = original / "training.db"
    require(control["status"] == "PASS" and all(control["gates"].values()) and
            control["database_sha256"] == frozen[database] and control["split_sha256"] == legacy.SPLIT_SHA and
            candidate["registered"] == 255 and candidate["points"] == 76919 and candidate["phase"] == "475F" and
            candidate["input_sha256"] == control["registration"]["receipt_sha256"], "Repaired map lineage")
    model = root / "phase475f-refine-20261214-183743" / "sparse" / "0"
    frozen.update({audit: AUDIT, model.parent.parent / "receipt.json": candidate["receipt_sha256"],
                   wheel: legacy.WHEEL_SHA, binary: digest(binary), DOC / "phase325_room_metadata_split.json": legacy.SPLIT_SHA})
    require({p.stem for p in model.glob("*.bin")} == set(candidate["sha256"]), "Map inventory")
    frozen.update({model / (name + ".bin"): pin for name, pin in candidate["sha256"].items()})
    for path, pin in frozen.items():
        identify(path, pin)
    return model, database, roles, positions, evidence, candidate, frozen


def audit_map(model, db, roles, evidence, candidate):
    # Retain the complete P391 backlink and feature audit. Change only the two
    # authenticated reconstruction cardinalities, not the database expectations.
    source = inspect.getsource(primary.audit_geometry)
    for old, new in (("len(images) == 251", "len(images) == 255"),
                     ("len(reconstruction.points3D) == 44676", "len(reconstruction.points3D) == 76919")):
        require(source.count(old) == 1, "Original geometry audit changed")
        source = source.replace(old, new)
    local = {}
    exec(compile(source, "<phase496-geometry>", "exec"), vars(primary), local)
    recon = pycolmap.Reconstruction(str(model))
    camera, audit = local["audit_geometry"](recon, db, roles["train"], roles["train"], evidence["count_contract"])
    require(audit["tracked_observations"] == candidate["observations"] and
            camera.params.tolist() == candidate["intrinsics"], "Geometry differs from independent audit")
    return recon, camera, audit


def report_grid(ids):
    counts = np.bincount(ids[ids >= 0], minlength=16)
    exterior = int(sum(counts[:15]))
    breadth = int(sum(counts[:15] >= 5))
    return dict(grid=counts.reshape(4, 4).tolist(), outside_cell_15=exterior,
                other_cells_ge5=breadth, passed=exterior >= 29 and breadth >= 3)


def support(recon, camera, positions):
    images = recon.images
    by_rank = {positions[image.name]: i for i, image in images.items()}
    require(300 not in by_rank, "Unexpected training rank")
    a, b = by_rank[299], by_rank[301]
    poses = {i: image.cam_from_world().matrix() for i, image in images.items()}
    calib = camera.params
    ids = [{pt.point3D_id for pt in images[i].points2D if pt.has_point3D()} for i in (a, b)]
    common = sorted(ids[0] & ids[1])
    accepted, errors = [], dict(no_third=0, pair_projection=0, parallax=0, third_projection=0)
    margin = np.cos(np.deg2rad(1.5))
    for pid in common:
        point = recon.points3D[pid]
        xyz = np.asarray(point.xyz).reshape(1, 3)
        valid = {}
        observed = set()
        for link in point.track.elements:
            i = link.image_id
            observed.add(i)
            pixel = np.array(images[i].points2D[link.point2D_idx].xy, copy=True)
            depth, xy = geometry.project(xyz, poses[i], calib)
            if (np.isfinite(depth[0]) and depth[0] > 0 and np.isfinite(xy).all() and
                    np.linalg.norm(xy[0] - pixel) <= 2.0):
                valid.setdefault(i, []).append(pixel)
        require({a, b} <= observed, "Bracket track lacks backlink")
        if len(observed) < 3:
            errors["no_third"] += 1
        elif a not in valid or b not in valid:
            errors["pair_projection"] += 1
        else:
            rays = [geometry.rays(np.asarray(valid[i]), poses[i], calib) for i in (a, b)]
            if not np.any(np.abs(rays[0] @ rays[1].T) <= margin):
                errors["parallax"] += 1
            elif len(valid) < 3:
                errors["third_projection"] += 1
            else:
                accepted.append(xyz[0])
    require(sum(errors.values()) + len(accepted) == len(common), "Support accounting")
    xyz = np.array(accepted, dtype=np.float64).reshape(-1, 3)
    labels = []
    for rank in (1, 2, 3):
        proxy, _ = carrier.bracket_pose(rank, {"a": poses[a], "b": poses[b]}, {"a": 0, "b": 4})
        visible, cells = geometry.raster_cells(xyz, proxy, calib)
        label = np.full(len(xyz), -1, dtype=int)
        label[visible] = cells
        labels.append(label)
    mid = labels[1]
    stable = mid[(mid == labels[0]) & (mid == labels[2])]
    grids = {key: report_grid(value) for key, value in zip(("25", "50", "75", "stable"), [*labels, stable], strict=True)}
    return dict(shared=len(common), rejected=errors, qualifying=len(accepted), grids=grids,
                status="PASS" if all(row["passed"] for row in grids.values()) else "INSUFFICIENT")


def development(args, db, recon, camera, roles, positions, evidence):
    parent_path = args.root / "phase391-room-dev-20261211-104333.json"
    parent = fallback.authenticate_parent(parent_path, roles, evidence)
    names = roles["dev"]
    hashes = {name: row["sha256"] for name, row in (parent["poses"] | parent["rejected"]).items()}
    by_name = {im.name: im for im in recon.images.values()}
    poses, rejected, attempts = {}, {}, {}
    with TemporaryDirectory(prefix="phase496-") as tmp:
        folder, features = Path(tmp) / "dev", Path(tmp) / "features.db"
        folder.mkdir(mode=0o700)
        require(primary.stage_development(args.images, folder, names) == hashes, "Development content changed")
        legacy.extract_dev(folder, features, names, camera)
        with closing(legacy.open_db(features)) as dev:
            entries = legacy.database_records(dev)
            require(sorted(entries) == names, "Unexpected development cohort")
            for name in names:
                image_id, camera_id = entries[name]
                require(dev.execute("select width,height from cameras where camera_id=?", (camera_id,)).fetchone()
                        == primary.SIZE, "Development size")
                keys = legacy.table_array(dev, "keypoints", image_id, "<f4", {2, 4, 6})
                desc = legacy.table_array(dev, "descriptors", image_id, np.uint8, {128})
                require(len(keys) == len(desc), "Development feature alignment")
                nearest = sorted(by_name, key=lambda n: (abs(positions[n] - positions[name]), n))[:72]
                neighbors = nearest[:legacy.NEIGHBORS]
                matches = legacy.assemble(db, desc, [by_name[n] for n in neighbors])
                xy = np.array([keys[q, :2] for q, _ in matches], dtype=np.float64).reshape(-1, 2)
                xyz = np.array([recon.points3D[p].xyz for _, p in matches]).reshape(-1, 3)
                pose, quality = legacy.localize(camera, xy, xyz)
                row = dict(name=name, role="dev", sha256=hashes[name], image_size=list(primary.SIZE),
                           model="PINHOLE", intrinsics=camera.params.tolist(), quality=quality, neighbors=neighbors)
                attempts[name] = [dict(neighbor_count=24, minimum_distinct_neighbor_votes=1,
                                       accepted=pose is not None, quality=quality, neighbors=neighbors)]
                if pose is not None:
                    q = np.asarray(pose.rotation.quat)
                    if q[3] < 0:
                        q = -q
                    poses[name] = dict(row, qvec=q[[3, 0, 1, 2]].tolist(), tvec=np.asarray(pose.translation).tolist())
                else:
                    result, extra, passed = fallback.locate(db, recon, camera, keys, desc, nearest, by_name, row)
                    attempts[name].extend(dict(r, neighbors=nearest[:r["neighbor_count"]]) for r in extra)
                    (poses if passed else rejected)[name] = result
    identify(parent_path, fallback.PARENT_SHA)
    require(sorted(poses.keys() | rejected.keys()) == names and not poses.keys() & rejected.keys(), "Missing pose")
    return dict(status="PASS" if len(poses) == 15 else "FAIL", dev_reads=15, poses=poses, rejected=rejected,
                attempts=attempts, thresholds=parent["thresholds"], parent_sha256=fallback.PARENT_SHA,
                camera_coordinate_convention="COLMAP pixel corners; W2C qvec wxyz", sift_threads=3)


def run(args):
    model, database, roles, positions, evidence, candidate, frozen = inputs(args.root, args.wheel)
    try:
        with closing(legacy.open_db(database)) as db:
            recon, camera, audit = audit_map(model, db, roles, evidence, candidate)
            result = dict(phase=496, mode="support", map_audit=audit, audit_sha256=AUDIT,
                          model_sha256=candidate["sha256"], database_sha256=frozen[database],
                          split_sha256=legacy.SPLIT_SHA, wheel_sha256=legacy.WHEEL_SHA,
                          pycolmap=pycolmap.__version__, numpy=np.__version__, blas_threads_requested=1,
                          script_sha256=digest(Path(__file__)), imports={Path(m.__file__).name: pin for m, pin in PINS.items()},
                          source_train_reads=0, dev_reads=0, final_reads=0, final_roles_sealed=41,
                          **support(recon, camera, positions))
            if args.mode == "development":
                require(result["status"] == "PASS", "Insufficient training support")
                identify(args.support, args.support_sha256)
                require(read(args.support) == result, "Reviewed support differs")
                details = development(args, db, recon, camera, roles, positions, evidence)
                identify(args.support, args.support_sha256)
                return dict(result, mode="development", support_sha256=args.support_sha256,
                            support_status=result["status"], **details)
            return result
    finally:
        for path, pin in frozen.items():
            identify(path, pin)
        wal = database.with_name(database.name + "-wal")
        require(not wal.exists() or wal.stat().st_size == 0, "Training database WAL")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--mode", choices=("support", "development"), required=True)
    for name in ("root", "wheel", "out", "images", "support"):
        cli.add_argument("--" + name, type=Path, required=name in ("root", "wheel", "out"))
    cli.add_argument("--support-sha256")
    args = cli.parse_args()
    extras = (args.images, args.support, args.support_sha256)
    require(all(extras) if args.mode == "development" else not any(extras), "Wrong mode arguments")
    os.umask(0o077)
    with args.out.open("x") as dest:
        try:
            result = run(args)
            payload = json.dumps(result, sort_keys=True, allow_nan=False, indent=2)
        except Exception as exc:
            json.dump(dict(phase=496, mode=args.mode, status="ERROR", detail=str(exc)), dest)
            raise
        dest.write(payload + "\n")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
