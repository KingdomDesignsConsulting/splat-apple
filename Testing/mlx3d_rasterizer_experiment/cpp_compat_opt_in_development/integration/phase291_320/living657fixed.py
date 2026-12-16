"""One fixed-PINHOLE replay of the authenticated 286-image training graph."""
import argparse
from pathlib import Path
import shutil
import sqlite3
import living657map as m
from living657map import first, digest, require, write_stage

PIN="151216fa7458635fb87fed1c264cca948364cb18628bd2a68f4825a427130e20"
PRIOR="69dd27060a66b1f136248b156311b36baed1f20ea1d8cc0e1f4abcb0bdb535b8"
MATCH="edaa8208d6c3fe01e45545371fe590534fa2d6393213e7845715fa4b5bedca57"


def unchanged(original, private):
    with sqlite3.connect(original.as_uri()+"?mode=ro&immutable=1",uri=True) as a, \
            sqlite3.connect(private.as_uri()+"?mode=ro&immutable=1",uri=True) as b:
        for table in ("images","keypoints","descriptors","matches","two_view_geometries"):
            query=f"SELECT * FROM {table} ORDER BY rowid"
            require(all(x==y for x,y in zip(a.execute(query),b.execute(query),strict=True)),table)


def fixed(pc,np,images,file,pin,out):
    require(digest(file)==pin,"Original graph")
    private=out/"mapping.db"
    shutil.copyfile(file,private)
    require(digest(private)==pin,"Clone")
    db=pc.Database.open(str(private))
    require(db.num_cameras()==1,"Shared camera")
    cam=db.read_camera(1)
    require(cam.model==pc.CameraModelId.PINHOLE and (cam.width,cam.height)==first.SIZE,"Lens")
    cam.params=np.array(params)
    cam.has_prior_focal_length=True
    db.update_camera(cam)
    db.close()
    unchanged(file.resolve(),private)
    dest=out/"models"
    dest.mkdir()
    settings=pc.IncrementalPipelineOptions(num_threads=3,random_seed=17,ba_use_gpu=False,
             multiple_models=True,ba_global_max_num_iterations=35,max_runtime_seconds=120,
             ba_refine_focal_length=False,ba_refine_principal_point=False,ba_refine_extra_params=False)
    settings.mapper.abs_pose_refine_focal_length=False
    settings.mapper.abs_pose_refine_extra_params=False
    maps=pc.incremental_mapping(str(private),str(images),str(dest),options=settings)
    require(len(maps)>0,"No models")
    models={}
    for model in sorted(dest.iterdir()):
        s=m.inspect(pc,np,model)
        require(s["camera"]["params"]==params,"Calibration drift")
        models[int(model.name)]=dict(images=s["total"],points=s["points"],observations=s["observations"],
            min_support=s["min_support"],collapsed=s["collapsed"],mean_error=s["mean_error"])
    require(sorted((v.num_reg_images(),v.num_points3D()) for v in maps.values())==
            sorted((r["images"],r["points"]) for r in models.values()),"Readback")
    key=min(models,key=lambda k:(-models[k]["images"],-models[k]["points"],k))
    model=dest/str(key)
    summary=m.inspect(pc,np,model)
    write_stage(out/"poses.json",**summary)
    files={p.name:digest(p) for p in model.iterdir() if p.is_file()}
    require({"images.bin","cameras.bin","points3D.bin"}<=files.keys(),"Model files")
    unchanged(file.resolve(),private)
    require(digest(file)==pin,"Graph changed")
    return dict(models=models,chosen=key,files=files,poses=digest(out/"poses.json"),
                mapped=summary["total"],points=summary["points"],source_reads=0,database=pin,
                mapping_db=digest(private),prior=PRIOR,adapter=digest(Path(__file__)),disposition="REVIEW")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=["mapfixed"])
    for name in ("wheel","prepared","match","prior","out"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--match-sha",required=True)
    a=cli.parse_args()
    require(digest(Path(m.__file__))==PIN and digest(a.prior)==PRIOR and a.match_sha==MATCH,"Evidence")
    params=m.json.loads(a.prior.read_bytes())["camera"]["params"]
    first.mapping=fixed
    m.main(a)
