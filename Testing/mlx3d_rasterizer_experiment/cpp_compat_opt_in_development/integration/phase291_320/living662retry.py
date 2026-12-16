"""CPU training-only mapper with independently verified old-original-only trim."""
import numpy as np
from pathlib import Path
import json
import resource
import shutil
from time import monotonic
import living661 as bridge
from living661 import ORIGINALS,SIZE,first,digest,require,write_stage

HELPER="d3e8776e7a1a3aad55e41089301a408dc14bcbddddf2e2978b80629c31daf31b"


MATCHER="27113ebda16b31cb6f8cb14b209ac15370515ce796daf785aa6bea1afb93fe46"


def stage(folder,sha,name,a):
    report=folder/"report.json"
    require(digest(report)==sha,"Input receipt")
    r=json.loads(report.read_bytes())
    require(r["status"]=="PASS" and r["stage"]==name and r["script"]==(MATCHER if name=="bridge" else HELPER)
            and (name!="bridge" or r["helper"]==HELPER)
            and r["original"]==bridge.EXHAUSTIVE and r["export"]==a.export_sha
            and r["prior"]==bridge.PRIOR,"Input provenance")
    return r


def inventory(r,names,lens):
    order={n:i for i,n in enumerate(names)}
    ids=sorted(r.reg_image_ids(),key=lambda k:order[r.image(k).name])
    valid=set(ids)
    require(len(ids)>=2 and all(im.name in names for im in r.images.values()),"Registration set")
    table={}
    original=set()
    centers=[]
    for i in ids:
        im=r.image(i)
        n=im.name
        require(n not in table,"Duplicate name")
        if n in ORIGINALS:
            original.add(i)
            size,cid=first.SIZE,1
        else:
            size,cid=SIZE,2
        cam=r.camera(im.camera_id)
        require(im.camera_id==cid and (cam.width,cam.height)==size and
                cam.model.name=="PINHOLE" and
                np.array_equal(cam.params,lens if cid==1 else np.asarray(lens)*SIZE[0]/first.SIZE[0]),"Lens drift")
        w=im.cam_from_world()
        mat=w.matrix()
        require(np.isfinite(mat).all() and abs(np.linalg.det(mat[:,:3])-1)<1e-8,"Invalid pose")
        centers.append(im.projection_center())
        table[n]=dict(w2c=mat.tolist(),camera=cid,params=cam.params.tolist(),
                      size=list(size),distinct=0,original_tracks=0)
    errors=[]
    pixels={i:[] for i in valid}
    observations=single=both=0
    retained=set()
    for pid,p in r.points3D.items():
        require(np.isfinite(p.xyz).all() and np.isfinite(p.error) and p.error>=0,"Point")
        errors.append(p.error)
        views=set()
        for el in p.track.elements:
            i,k=el.image_id,el.point2D_idx
            require(i in valid and 0<=k<r.image(i).num_points2D()
                    and r.image(i).point2D(k).point3D_id==pid,"Backlink")
            observations+=1
            pixels[i].append((*p.xyz,*r.image(i).point2D(k).xy))
            views.add(i)
        signal=len(views & original)>=2
        if signal:
            retained.add(pid)
        single+=int(len(views)<2)
        both+=int(bool(views & original) and bool(views-original))
        for i in views:
            record=table[r.image(i).name]
            record["distinct"]+=1
            record["original_tracks"]+=int(signal)
    require(errors and sum(r.image(i).num_points3D for i in ids)==observations,"Observation count")
    gaps=np.linalg.norm(np.diff(centers,axis=0),axis=1)
    require(np.isfinite(gaps).all() and np.median(gaps)>0,"Center spread")
    residual=[]
    for i in ids:
        record=table[r.image(i).name]
        if pixels[i]:
            obs=np.asarray(pixels[i])
            w=np.asarray(record["w2c"])
            X=obs[:,:3]@w[:,:3].T+w[:,3]
            require(np.isfinite(X).all() and np.all(X[:,2]>0),"Behind-camera observation")
            fx,fy,cx,cy=record["params"]
            pred=X[:,:2]/X[:,2:]*(fx,fy)+(cx,cy)
            residual.append(np.linalg.norm(pred-obs[:,3:],axis=1))
    actual=np.concatenate(residual)
    require(len(actual)==observations and np.isfinite(actual).all(),"Pixel residual")
    summary=dict(pixel_error=np.percentile(actual,[50,90,99]).tolist(),mean_pixel=float(actual.mean()),
                 mapped=len(ids),points=len(errors),observations=observations,single_camera_tracks=single,
                 stored_mean_error=float(np.mean(errors)),stored_reprojection=np.percentile(errors,[50,90,99]).tolist(),
                 collapsed=int((gaps<.01*np.median(gaps)).sum()),originals=len(original),bridges=len(ids)-len(original),
                 linked_points=both,original_points=len(retained),
                 eligible=sum(v["distinct"]>=30 for k,v in table.items() if k in ORIGINALS),
                 eligible_bridge=sum(v["distinct"]>=30 for k,v in table.items() if k not in ORIGINALS),
                 eligible_trim=sum(v["original_tracks"]>=30 for k,v in table.items() if k in ORIGINALS))
    return summary,table,retained

def trim(pc,model,root,a,names,lens,full,keep):
    r=pc.Reconstruction(str(model))
    coords={i:r.point3D(i).xyz.copy() for i in keep}
    for pid in set(r.points3D)-keep:
        r.delete_point3D(pid)
    for i in list(r.reg_image_ids()):
        if r.image(i).name not in ORIGINALS:
            r.deregister_frame(r.image(i).frame_id)
    interim=root/"subset"
    interim.mkdir()
    r.write(str(interim))
    r=pc.Reconstruction(str(interim))
    require(all(im.name in ORIGINALS for im in r.images.values()),"Non-original retained")
    r.extract_colors_for_all_images(str(a.prepared/"images"))
    final=root/"originals"
    final.mkdir()
    r.write(str(final))
    r=pc.Reconstruction(str(final))
    s,poses,retained=inventory(r,names,lens)
    require(keep==retained==set(r.points3D) and
            all(np.array_equal(coords[i],r.point3D(i).xyz) for i in keep),"Trimmed geometry drift")
    require(set(poses)==set(full)&ORIGINALS and all(
            np.allclose(p["w2c"],full[n]["w2c"],rtol=0,atol=1e-12) and
            p["distinct"]==full[n]["original_tracks"] for n,p in poses.items()),"Trimmed camera drift")
    return s,final


def main(a):
    t=monotonic()
    require(digest(Path(bridge.__file__))==HELPER,"Bridge source")
    pc=bridge.init(a)
    names,lens=bridge.inventory(a)
    src=stage(a.source,a.source_sha,"bridge",a)
    stage(a.features,src["source"],"features",a)
    images=a.features/"images"
    require(sorted(p.name for p in images.iterdir())==sorted(names),"Image tree")
    for n in names:
        source=(a.prepared if n in ORIGINALS else a.export)/"images"/n
        require(digest(source)==digest(images/n),"Training pixels")
    source=a.source/"training.db"
    private=a.out/"mapping.db"
    shutil.copyfile(source,private)
    require(digest(private)==src["database"] and src["graph"]["added_verified"]["linked_original"]>0,"Matches")
    dest=a.out/"models"
    dest.mkdir()
    settings=pc.IncrementalPipelineOptions(num_threads=3,random_seed=17,ba_use_gpu=False,
             multiple_models=True,ba_global_max_num_iterations=35,max_runtime_seconds=1300,
             ba_refine_focal_length=False,ba_refine_principal_point=False,ba_refine_extra_params=False)
    settings.mapper.abs_pose_refine_focal_length=False
    settings.mapper.abs_pose_refine_extra_params=False
    maps=pc.incremental_mapping(str(private),str(images),str(dest),options=settings)
    require(len(maps)>0,"Empty mapping")
    stats={}
    for folder in sorted(dest.iterdir()):
        r=pc.Reconstruction(str(folder))
        stats[int(folder.name)]=inventory(r,names,lens)[0]
    require(sorted((v.num_reg_images(),v.num_points3D()) for v in maps.values())==
            sorted((v["mapped"],v["points"]) for v in stats.values()),"Model readback")
    best=min(stats,key=lambda i:(-stats[i]["eligible_trim"],-stats[i]["eligible"],
                                 -stats[i]["original_points"],i))
    model=dest/str(best)
    s,table,keep=inventory(pc.Reconstruction(str(model)),names,lens)
    write_stage(a.out/"poses.json",**s,poses=table)
    summary,final=trim(pc,model,a.out,a,names,lens,table,keep)
    require(summary["eligible"]==s["eligible_trim"] and not summary["single_camera_tracks"],"Eligible originals")
    require(digest(source)==src["database"] and digest(a.original)==bridge.EXHAUSTIVE,"Graph mutation")
    files=lambda d:{p.name:digest(p) for p in d.iterdir() if p.is_file()}
    first.limits(a.out)
    write_stage(a.out/"report.json",stage=a.stage,status="PASS",script=digest(Path(__file__)),helper=HELPER,matcher=MATCHER,
                source=a.source_sha,export=a.export_sha,models=stats,chosen=best,files=files(model),
                trimmed=summary,trim_files=files(final),poses=digest(a.out/"poses.json"),
                gpu=False,threads=3,seed=17,test_reads=0,elapsed=monotonic()-t,
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=["mapbridge"])
    for key in ("wheel","original","prepared","prior","export","out","source","features"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--export-sha",required=True)
    cli.add_argument("--source-sha",required=True)
    main(cli.parse_args())
