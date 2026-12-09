"""Recover the complete training cohort by aligning two train-only submaps."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
from time import perf_counter

import run_phase326_room_train_map as original
from recover_phase326_sqlite_header import ORIGINAL_SHA256, prove_header_only
from repair_phase326_room_overlap24 import (
    INITIAL_DB_SHA256, INITIAL_MUTATED_DB_SHA256, INITIAL_PINS, INITIAL_LOG_SHA256,
    HEADER_RECOVERY_LOG_SHA256, feature_digest, require_empty_wal,
)

MODEL_PINS = {
    "0": dict(
        cameras="35e0e9787ddd6ca086f5262f8bb4d9739b502f1fc839d68b0f1aa0a9b7a7e92e",
        frames="8ba571fda7149299cdeffd35fb8f24526719a7b49b99408a7b6f59b50d74dba7",
        images="1a5e8edaa31bcfba44ba40d46955dc0e5c880f58db0a7568d92b0f6bda15dbcc",
        points3D="de926d419d9542ccdec93424ac5095382a4c734591e877f8b2fe212ae8331402",
        rigs="73e4d5f0da0a84a5711b46ae716a149f1532832f95bb09b4b01e73cf2c5afbe9",
    ),
    "1": dict(
        cameras="8e463768a1d37f3c22b03ecc01fb858a054a77bc5b84a93848bda4fcdc59cc41",
        frames="6a2c9a4c767bb5679ec35b1bdd089172a8d4a3c6e616483462cb1b7f53112736",
        images="e7a31b4b57f1cb931d68471f5f6df6890ecf0c03b66b0676adc13c352cc95930",
        points3D="9343af53be97cbf013e1623b1494407153859807591d7eda61974f318df33832",
        rigs="73e4d5f0da0a84a5711b46ae716a149f1532832f95bb09b4b01e73cf2c5afbe9",
    ),
}
MIN_SHARED = 15
MIN_FEATURES = 30
MAX_CENTER_FRACTION = .05
MAX_ANGLE_DEG = 5.
MAX_REPROJ = 4.
MIN_REPROJ_INLIER_FRACTION = .50
MAX_MEAN_INCREASE = .25
MAX_POINT_P95_INCREASE = .75
LIMIT_SECONDS = 1800
require = original.require


def read(path):
    return json.loads(path.read_text())


def authenticate_source(source):
    for name, sha in INITIAL_PINS.items():
        require(original.digest(source/name) == sha,"Original run metadata changed")
    require(original.digest(source.with_suffix(".log")) == INITIAL_LOG_SHA256 and
            original.digest(source.with_suffix(".recovery.log")) == HEADER_RECOVERY_LOG_SHA256,
            "Original run outcome changed")
    for model, files in MODEL_PINS.items():
        for field, sha in files.items():
            require(original.digest(source/"models"/model/(field+".bin")) == sha,"Source submap changed")
    path = source/"training.db"
    require_empty_wal(path)
    proof = prove_header_only(path, INITIAL_DB_SHA256)
    require(proof["post_mapping_sha256"] == INITIAL_MUTATED_DB_SHA256,"Original train DB changed")
    return proof


def reprojection(np, transform, intrinsics, xyz, xy):
    coords = xyz @ transform[:,:3].T + transform[:,3]
    valid = coords[:,2] > 0
    z = np.where(valid,coords[:,2],1)
    pixels = coords[:,:2] / z[:,None] * intrinsics[:2] + intrinsics[2:]
    errors = np.linalg.norm(pixels-xy,axis=1)
    return errors,valid


def prealignment(np, pc, primary, secondary):
    """Align donor and confirm support independently before using any donor pose."""
    primary_ids = set(primary.reg_image_ids())
    secondary_ids = set(secondary.reg_image_ids())
    shared = sorted(primary_ids & secondary_ids)
    added = sorted(secondary_ids-primary_ids)
    require((len(primary_ids),len(secondary_ids),len(shared),len(added)) == (251,24,20,4),
            "Original Room submap cardinalities changed")
    centers = np.array([primary.image(i).projection_center() for i in sorted(primary_ids)])
    radius = float(np.max(np.linalg.norm(centers-np.mean(centers,axis=0),axis=1)))
    require(math.isfinite(radius) and radius > 0,"Invalid primary camera extent")
    pc.set_random_seed(original.SEED)
    similarity = pc.align_reconstructions_via_reprojections(
        secondary,primary,min_inlier_observations=MIN_REPROJ_INLIER_FRACTION,max_reproj_error=MAX_REPROJ)
    require(similarity is not None,"Shared-image reprojection alignment failed")
    rotation = np.asarray(similarity.rotation.matrix())
    translation = np.asarray(similarity.translation)
    require(math.isfinite(similarity.scale) and similarity.scale > 0 and
            np.isfinite(translation).all() and np.allclose(rotation.T @ rotation,np.eye(3),rtol=0,atol=1e-10)
            and abs(np.linalg.det(rotation)-1) <= 1e-10,"Improper or nonfinite similarity transform")
    secondary.transform(similarity)

    rows = []
    for index in shared:
        a,b = primary.image(index),secondary.image(index)
        require(a.name == b.name and a.num_points2D() == b.num_points2D(),"Shared feature index changed")
        pa,pb = (np.asarray(image.cam_from_world().matrix()) for image in (a,b))
        qa,qb = (np.asarray(image.projection_center()) for image in (a,b))
        cosine = (np.trace(pa[:,:3] @ pb[:,:3].T)-1)/2
        angle = math.degrees(math.acos(float(np.clip(cosine,-1,1))))
        normalized_distance = float(np.linalg.norm(qa-qb)/radius)
        xy, a_xyz, b_xyz = [],[],[]
        for u,v in zip(a.points2D,b.points2D,strict=True):
            if u.has_point3D() and v.has_point3D():
                require(np.array_equal(u.xy,v.xy),"Shared 2D observation differs")
                xy.append(u.xy)
                a_xyz.append(primary.point3D(u.point3D_id).xyz)
                b_xyz.append(secondary.point3D(v.point3D_id).xyz)
        observations = len(xy)
        if observations:
            errors_a,valid_a = reprojection(np,pa,a.camera.params,np.array(b_xyz),np.array(xy))
            errors_b,valid_b = reprojection(np,pb,b.camera.params,np.array(a_xyz),np.array(xy))
            support = float(np.mean(valid_a & valid_b & (errors_a<=MAX_REPROJ) & (errors_b<=MAX_REPROJ)))
        else:
            support = 0.
        passed = (observations >= MIN_FEATURES and normalized_distance <= MAX_CENTER_FRACTION
                  and angle <= MAX_ANGLE_DEG and support >= MIN_REPROJ_INLIER_FRACTION)
        rows.append(dict(name=a.name,observations=observations,bidirectional_fraction=support,
                         center_fraction=normalized_distance,rotation_degrees=angle,passed=passed))
    summary = dict(shared=rows,shared_passing=sum(row["passed"] for row in rows),radius=radius,
                   scale=float(similarity.scale),rotation_determinant=float(np.linalg.det(rotation)),
                   added_names=[secondary.image(i).name for i in added])
    return primary_ids, added, summary


def pose_seed(np, pc, primary, secondary, primary_ids, added):
    """Construct a single-calibration reconstruction containing poses and features only."""
    result = pc.Reconstruction()
    original_camera = next(iter(primary.cameras.values()))
    camera = pc.Camera(camera_id=original_camera.camera_id,model="PINHOLE",
                       width=original_camera.width,height=original_camera.height,params=original_camera.params)
    result.add_camera(camera)
    rig = pc.Rig(rig_id=1)
    rig.add_ref_sensor(camera.sensor_id)
    result.add_rig(rig)
    for identifier in sorted(primary_ids | set(added)):
        src = (primary if identifier in primary_ids else secondary).image(identifier)
        image = pc.Image(name=src.name,camera_id=camera.camera_id,image_id=identifier,
                         keypoints=np.asarray([p.xy for p in src.points2D]))
        frame = pc.Frame(frame_id=identifier,rig_id=rig.rig_id)
        frame.add_data_id(image.data_id)
        frame.rig_from_world = src.cam_from_world()
        image.frame_id = frame.frame_id
        result.add_frame(frame)
        result.add_image(image)
        result.register_frame(frame.frame_id)
    return result


def geometry_quality(np,reconstruction,primary_ids,added,primary_mean,primary_p95):
    reprojection_mean = float(reconstruction.compute_mean_reprojection_error())
    p95 = float(np.quantile([p.error for p in reconstruction.points3D.values()],.95))
    rows = []
    for identifier in added:
        image = reconstruction.image(identifier)
        tracked = [p for p in image.points2D if p.has_point3D()]
        linked = 0
        for p in tracked:
            track = reconstruction.point3D(p.point3D_id).track.elements
            linked += any(element.image_id in primary_ids for element in track)
        if tracked:
            xyz = np.asarray([reconstruction.point3D(p.point3D_id).xyz for p in tracked])
            xy = np.asarray([p.xy for p in tracked])
            residual,valid = reprojection(np,image.cam_from_world().matrix(),image.camera.params,xyz,xy)
            all_positive = bool(np.all(valid))
            p95_view = float(np.quantile(residual,.95))
        else:
            all_positive, p95_view = False,None
        passed = (len(tracked) >= MIN_FEATURES and linked >= MIN_FEATURES and all_positive
                  and p95_view is not None and p95_view <= MAX_REPROJ)
        rows.append(dict(name=image.name,observations=len(tracked),linked_to_primary=linked,
                         all_positive=all_positive,p95_px=p95_view,passed=passed))
    return dict(
        reprojection_mean_pixels=reprojection_mean,point_error_p95_pixels=p95,added_view_quality=rows,
        passed=math.isfinite(reprojection_mean) and math.isfinite(p95)
               and reprojection_mean <= primary_mean + MAX_MEAN_INCREASE
               and p95 <= primary_p95 + MAX_POINT_P95_INCREASE and all(r["passed"] for r in rows),
    )


def run(args):
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = str(original.THREADS)
    original.authenticate_pycolmap(args.wheel)
    import numpy as np
    import pycolmap as pc

    began = perf_counter()
    require(original.digest(Path(original.__file__)) == ORIGINAL_SHA256,
            "Original train-only builder identity differs")
    source = args.original_run
    original_hash = authenticate_source(source)
    names = original.split(args.manifest)
    primary = pc.Reconstruction(str(source/"models"/"0"))
    secondary = pc.Reconstruction(str(source/"models"/"1"))
    require(all(image.name in names for model in (primary,secondary) for image in model.images.values())
            and len(primary.cameras) == len(secondary.cameras) == 1
            and all(camera.model.name == "PINHOLE" for model in (primary,secondary) for camera in model.cameras.values()),
            "Source submaps are not restricted to the training camera and cohort")
    primary_mean = float(primary.compute_mean_reprojection_error())
    primary_p95 = float(np.quantile([p.error for p in primary.points3D.values()],.95))
    args.out.mkdir()
    stage = "alignment"
    try:
        original.write_stage(args.out/"protocol.json",phase=326,method="aligned-train-submaps",
                             runner_sha256=original.digest(Path(__file__)),
                             phase325_manifest_sha256=original.MANIFEST_SHA256, source_models_sha256=MODEL_PINS,
                             original_header_proof=original_hash,source_map_reads=0,source_pose_seed=False,
                             partial_train_pose_seed=True,heldout_image_reads=0,
                             options=dict(min_shared=MIN_SHARED,min_features=MIN_FEATURES,
                                          max_center_fraction=MAX_CENTER_FRACTION,max_rotation_deg=MAX_ANGLE_DEG,
                                          max_reproj_px=MAX_REPROJ,min_bidirectional_fraction=MIN_REPROJ_INLIER_FRACTION,
                                          max_mean_increase=MAX_MEAN_INCREASE,max_point_p95_increase=MAX_POINT_P95_INCREASE))
        primary_ids, added, alignment = prealignment(np,pc,primary,secondary)
        original.write_stage(args.out/"alignment.json",**alignment)
        require(alignment["shared_passing"] >= MIN_SHARED,"Independent shared-view alignment support too small")
        stage = "staging"
        training = args.out/"train_images"
        staged = original.stage_images(source/"train_images",training,names)
        require(staged == read(source/"staged.json")["training_views"],"Source training pixels changed")
        db = args.out/"training.db"
        shutil.copyfile(source/"training.db",db)
        require(original.digest(db) == INITIAL_MUTATED_DB_SHA256,"Original feature clone differs")
        inventory = original.database_inventory(db,names)
        require_empty_wal(db)
        feature_sha = feature_digest(db)
        held = args.out/"triangulation-input.db"
        shutil.copyfile(db,held)
        require(original.digest(held) == INITIAL_MUTATED_DB_SHA256,"Triangulation copy differs")
        seed = pose_seed(np,pc,primary,secondary,primary_ids,added)
        require(seed.num_reg_images() == 255 and sorted(i.name for i in seed.images.values()) == names,
                "Known-pose seed enters wrong camera set")
        stage = "triangulation"
        options = pc.IncrementalPipelineOptions(num_threads=original.THREADS,random_seed=original.SEED,
                                                ba_use_gpu=False,ba_global_max_num_iterations=35,
                                                max_runtime_seconds=LIMIT_SECONDS)
        cache = args.out/"triangulated"
        cache.mkdir()
        recovered = pc.triangulate_points(seed,str(held),str(training),str(cache),clear_points=True,
                                          options=options,refine_intrinsics=False)
        stage = "bundle adjustment"
        ba = pc.BundleAdjustmentOptions(use_gpu=False,refine_focal_length=True,refine_principal_point=False,
                                        refine_extra_params=False)
        ba.solver_options.num_threads = original.THREADS
        ba.solver_options.max_num_iterations = 35
        ba.solver_options.max_solver_time_in_seconds = LIMIT_SECONDS
        pc.bundle_adjustment(recovered,ba)
        recovered.update_point_3d_errors()
        stage = "geometry validation"
        geometry = original.model_inventory(np,recovered,names)
        quality = geometry_quality(np,recovered,primary_ids,added,primary_mean,primary_p95)
        destination = args.out/"sparse"/"0"
        destination.mkdir(parents=True)
        recovered.write(str(destination))
        hashes = {p.name:original.digest(p) for p in destination.iterdir() if p.is_file()}
        require_empty_wal(held)
        raw_sha = original.digest(held)
        proof = prove_header_only(held,INITIAL_MUTATED_DB_SHA256) if raw_sha != INITIAL_MUTATED_DB_SHA256 else None
        require_empty_wal(db)
        require(original.digest(db) == INITIAL_MUTATED_DB_SHA256 and feature_digest(db) == feature_sha
                and original.digest(source/"training.db") == INITIAL_MUTATED_DB_SHA256,
                "Frozen train database or source features changed")
        complete = (geometry["registered_names"] == names and geometry["points"] >= 4096
                    and geometry["single_camera_tracks"] == 0 and quality["passed"])
        original.write_stage(args.out/"receipt.json",phase=326,status="PASS" if complete else "INCOMPLETE",
                             receipt_kind="aligned train-only submaps with fresh triangulation and BA",
                             phase325_manifest_sha256=original.MANIFEST_SHA256,training_views=staged,
                             registered_model_only_train=True,database_sha256=INITIAL_MUTATED_DB_SHA256,
                             database_inventory=inventory,model_files_sha256=hashes,feature_hashes=feature_sha,
                             triangulation_copy_sha256=raw_sha,triangulation_db_header_proof=proof,
                             source_map_reads=0,source_pose_seed=False,partial_train_pose_seed=True,
                             heldout_image_reads=0,fit_device="CPU only",alignment=alignment,quality=quality,
                             reprojection_mean_pixels=quality["reprojection_mean_pixels"],
                             point_error_p95_pixels=quality["point_error_p95_pixels"],
                             elapsed_seconds=perf_counter()-began,**geometry)
        print(f"Aligned training-only Room map: {len(geometry['registered_names'])}/255 cameras. "
              f"Quality gate: {quality['passed']}.",flush=True)
        return 0 if complete else 1
    except BaseException as error:
        original.write_stage(args.out/"failure.json",phase=326,status="FAILED",stage=stage,
                             error_type=type(error).__name__,elapsed_seconds=perf_counter()-began)
        raise


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("original-run","manifest","wheel","out"):
        cli.add_argument("--"+name,type=Path,required=True)
    return run(cli.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
