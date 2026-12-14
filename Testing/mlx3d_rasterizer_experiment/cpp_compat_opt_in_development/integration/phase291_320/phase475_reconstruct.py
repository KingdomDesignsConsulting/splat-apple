"""Room training-only incremental reconstruction and separate joint refinement."""
import argparse
import os
from pathlib import Path
from shutil import copyfile
from time import monotonic

import merge_phase326_room_submaps as baseline
from repair_phase326_room_overlap24 import retained_pairs, require_empty_wal
from run_phase326_room_train_map import digest, require, write_stage

HERE = Path(__file__).resolve().parent
ORIGINAL = "phase326-room-20261209-203629"
TARGETS = [f"DSCF{i}.JPG" for i in range(4973, 4977)]


def files(folder):
    return {p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()}


def check_db(db, expected):
    require_empty_wal(db)
    require(db.is_file() and not db.is_symlink() and digest(db) == expected, "Changed database")


def rebuild(pc, np, args, original, names):
    check_db(args.input, args.sha256)
    db = args.out/"working.db"
    copyfile(args.input, db)
    check_db(db, args.sha256)
    inventory = baseline.original.database_inventory(db, names)
    require(baseline.feature_digest(db) == baseline.feature_digest(original/"training.db"),
            "Training features changed")
    retained_pairs(original/"training.db", db)
    images = args.out/"train_images"
    require(not (original/"train_images").is_symlink(), "Linked training folder")
    staged = baseline.original.stage_images(original/"train_images", images, names)
    require(staged == baseline.read(original/"staged.json")["training_views"], "Training inputs changed")
    options = pc.IncrementalPipelineOptions(
        num_threads=3, random_seed=17, ba_use_gpu=False, ba_global_max_num_iterations=35,
        max_runtime_seconds=1800, ba_refine_focal_length=True, ba_refine_principal_point=False,
        multiple_models=True)
    models = args.out/"models"
    models.mkdir()
    maps = pc.incremental_mapping(str(db), str(images), str(models), options=options)
    require(maps, "No model")
    key = min(maps, key=lambda k: (-maps[k].num_reg_images(), -maps[k].num_points3D(), k))
    model = maps[key]
    require_empty_wal(db)
    if digest(db) != args.sha256:
        baseline.prove_header_only(db, args.sha256)
    check_db(args.input, args.sha256)
    return model, dict(inventory=inventory, selected=key, models=len(maps),
                       working_sha256=digest(db), train_reads=len(staged))


def refine(pc, args):
    require(digest(args.input) == args.sha256, "Unreviewed registration receipt")
    source = baseline.read(args.input)
    folder = args.input.parent/"sparse/0"
    require(source["phase"] == "475E" and source["status"] == "PASS" and
            files(folder) == source["hashes"], "Unqualified mapper result")
    model = pc.Reconstruction(str(folder))
    ba = pc.BundleAdjustmentOptions(use_gpu=False, refine_focal_length=True,
                                    refine_principal_point=False, refine_extra_params=False)
    ba.solver_options.num_threads = 3
    ba.solver_options.max_num_iterations = 35
    ba.solver_options.max_solver_time_in_seconds = 1800
    pc.bundle_adjustment(model, ba)
    require(files(folder) == source["hashes"], "Seed model changed")
    return model, dict(train_reads=0, mapper_db_sha256=source["input_sha256"])


def support(np, model, primary, names):
    stats = {}
    for key in model.reg_image_ids():
        image = model.image(key)
        if image.name not in names:
            continue
        points, anchors, linked = set(), set(), set()
        for obs in image.points2D:
            if obs.has_point3D():
                pid = obs.point3D_id
                points.add(pid)
                for link in model.point3D(pid).track.elements:
                    if link.image_id in primary:
                        linked.add(pid)
                        anchors.add(link.image_id)
        stats[image.name] = dict(points=len(points), linked=len(linked), anchors=len(anchors))
    return stats


def run(args):
    began = monotonic()
    base = baseline.original
    base.authenticate_pycolmap(args.wheel)
    import numpy as np
    import pycolmap as pc
    require(pc.__version__ == "3.13.0" and digest(Path(base.__file__)) == baseline.ORIGINAL_SHA256,
            "Pinned mapper required")
    pc.set_random_seed(17)
    original = args.root/ORIGINAL
    baseline.authenticate_source(original)
    names = base.split(HERE/"phase325_room_metadata_split.json")
    primary = pc.Reconstruction(str(original/"models/0"))
    ids = set(primary.reg_image_ids())
    missing = sorted(set(names) - {primary.image(i).name for i in ids})
    require(missing == TARGETS, "Training split changed")
    mean = float(primary.compute_mean_reprojection_error())
    p95 = float(np.quantile([v.error for v in primary.points3D.values()], .95))
    if args.phase == "475E":
        model, details = rebuild(pc, np, args, original, names)
    else:
        model, details = refine(pc, args)
    model.update_point_3d_errors()
    folder = args.out/"sparse/0"
    folder.mkdir(parents=True)
    model.write(str(folder))
    model = pc.Reconstruction(str(folder))
    geometry = base.model_inventory(np, model, names)
    added = sorted(set(model.reg_image_ids()) - ids)
    quality = baseline.geometry_quality(np, model, ids, added, mean, p95)
    links = support(np, model, ids, TARGETS)
    primary_unchanged = all(model.image(i).name == primary.image(i).name for i in ids if i in model.images)
    complete = (geometry["registered_names"] == names and geometry["points"] >= 4096
                and geometry["single_camera_tracks"] == 0 and primary_unchanged and quality["passed"]
                and sorted(links) == TARGETS and len(added) == 4
                and all(v["points"] >= 50 and v["linked"] >= 30 and v["anchors"] >= 2 for v in links.values()))
    baseline.authenticate_source(original)
    write_stage(args.out/"receipt.json", phase=args.phase, status="PASS" if complete else "INCOMPLETE",
                source_sha256=digest(Path(__file__)), input_sha256=args.sha256,
                heldout_reads=0, hashes=files(folder), baseline_mean=mean, baseline_p95=p95,
                links=links, quality=quality, elapsed_seconds=monotonic()-began, **details, **geometry)
    require(complete, "Room registration or quality gate failed")
    print(digest(args.out/"receipt.json"))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["475E", "475F"], required=True)
    for flag in ("root", "wheel", "input", "out"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    args.out.mkdir(mode=0o700)
    try:
        run(args)
    except Exception as exc:
        write_stage(args.out/"failure.json", phase=args.phase, error=str(exc))
        raise
