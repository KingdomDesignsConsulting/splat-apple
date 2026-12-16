"""Phase 661. Enrich an intact CPU SIFT graph with training-video bridge frames."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import sqlite3
from time import monotonic
import living657full as full
from living657full import first,base,digest,write_stage,require,read

FULL="e5cac712f0e07409b710623cda4b25c2e1334a79559d6411076bf8fe3b339e5b"
EXHAUSTIVE="191dd0664f620dad231f158851db09dd1f27d2a7f7549419084aba4c3659149b"
PRIOR="69dd27060a66b1f136248b156311b36baed1f20ea1d8cc0e1f4abcb0bdb535b8"
SIZE=(1600,900)
ORIGINALS=set(first.NAMES)
OVERLAP=6


def init(a):
    os.umask(0o077)
    signal.alarm(1790)
    a.out.mkdir(mode=0o700)
    first.limits(a.out)
    require(digest(Path(full.__file__))==FULL and digest(Path(first.__file__))==full.RUNNER
            and digest(Path(base.__file__))==first.LEGACY,"Helpers")
    require(os.environ.get("OMP_NUM_THREADS")=="3" and all(os.environ.get(k)=="1"
            for k in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS")),"Threads")
    base.authenticate_pycolmap(a.wheel)
    import pycolmap as pc
    require(pc.__version__=="3.13.0" and not pc.has_cuda,"CPU runtime")
    pc.set_random_seed(17)
    return pc


def inventory(a):
    require(digest(a.prior)==PRIOR and digest(a.original)==EXHAUSTIVE,"Original evidence")
    report=a.export/"report.json"
    require(digest(report)==a.export_sha,"Export pin")
    r=json.loads(report.read_bytes())
    require(r["status"]=="PASS" and r["evaluation_reads"]==0 and r["step"]==5 and (r["width"],r["height"])==SIZE,"Frame size")
    first.authenticated(a.prepared,full.PREP,"prepare")
    images=a.prepared/"images"
    first.check_set(images)
    ordered=sorted(r["frames"]+r["originals"],key=lambda x:x["source_frame"])
    require(len(ordered)==1143 and len(r["frames"])==857 and
            [x["name"] for x in r["originals"]]==first.NAMES,"Counts")
    indices=[x["source_frame"] for x in ordered]
    require(indices==list(range(0,5*1143,5)),"Cadence")
    for x in ordered:
        n=x["name"]
        if n in ORIGINALS:
            p=images/n
        else:
            require(n==f"Bridge_{x['source_frame']:06d}.jpg","Nontraining name")
            p=a.export/"images"/n
        require(p.is_file() and not p.is_symlink() and digest(p)==x["sha256"],"Photo integrity")
    names=[x["name"] for x in ordered]
    require(len(set(names))==len(names) and [n for n in names if n in ORIGINALS]==first.NAMES,"Training order")
    return names,json.loads(a.prior.read_bytes())["camera"]["params"]


def extract(pc,a,names,lens,file):
    import numpy as np
    from PIL import Image
    images=a.out/"images"
    images.mkdir()
    bridges=[]
    for n in names:
        if n in ORIGINALS:
            src=a.prepared/"images"/n
        else:
            src=a.export/"images"/n
            bridges.append(n)
            with Image.open(src) as im:
                require(im.size==SIZE and im.format=="JPEG" and im.mode=="RGB" and
                        im.getexif().get(274,1)==1,"Bridge format")
                im.verify()
        shutil.copyfile(src,images/n)
        require(digest(src)==digest(images/n),"Image copy")
    shutil.copyfile(a.original,file)
    require(digest(file)==EXHAUSTIVE,"Graph clone")
    cal=np.asarray(lens)*SIZE[0]/first.SIZE[0]
    reader=pc.ImageReaderOptions(camera_model="PINHOLE",camera_params=",".join(map(str,cal.tolist())))
    settings=pc.FeatureExtractionOptions(max_image_size=1600,num_threads=3,use_gpu=False)
    settings.sift.max_num_features=4096
    pc.extract_features(str(file),str(images),image_names=bridges,camera_mode=pc.CameraMode.SINGLE,
                        reader_options=reader,camera_model="PINHOLE",extraction_options=settings,device=pc.Device.cpu)
    db=pc.Database.open(str(file))
    require(db.num_cameras()==2,"Two calibrated lenses")
    for i,size,params in [(1,first.SIZE,lens),(2,SIZE,cal)]:
        camera=db.read_camera(i)
        require(camera.model==pc.CameraModelId.PINHOLE and (camera.width,camera.height)==size,"Lens")
        camera.params=np.array(params)
        camera.has_prior_focal_length=True
        db.update_camera(camera)
    db.close()


def match(pc,file,names):
    alias={n:f"Ordered_{i:06d}.jpg" for i,n in enumerate(names)}
    with sqlite3.connect(file) as db:
        db.executemany("UPDATE images SET name=? WHERE name=?",[(v,k) for k,v in alias.items()])
    options=pc.FeatureMatchingOptions(num_threads=3,use_gpu=False)
    pairs=pc.SequentialPairingOptions(overlap=OVERLAP,quadratic_overlap=False,loop_detection=False,
                                     expand_rig_images=False,num_threads=3)
    pc.match_sequential(str(file),matching_options=options,pairing_options=pairs,device=pc.Device.cpu)
    with sqlite3.connect(file) as db:
        db.executemany("UPDATE images SET name=? WHERE name=?",alias.items())


def verify(original,file,names,matched):
    import numpy as np
    with read(original) as old,read(file) as db:
        require(db.execute("PRAGMA integrity_check").fetchone()==("ok",),"SQLite")
        byid={i:n for i,n,c in db.execute("SELECT image_id,name,camera_id FROM images")
              if c==(1 if n in ORIGINALS else 2)}
        require(len(byid)==len(names) and set(byid.values())==set(names),"Name set")
        sizes=dict(db.execute("SELECT image_id,rows FROM keypoints"))
        desc=dict(db.execute("SELECT image_id,rows FROM descriptors WHERE cols=128"))
        require(sizes==desc and sizes.keys()==byid.keys(),"Descriptor set")
        rank={n:i for i,n in enumerate(names)}
        for table in ("images","keypoints","descriptors","matches","two_view_geometries"):
            column="image_id" if table in ("images","keypoints","descriptors") else "pair_id"
            for row in old.execute(f"SELECT * FROM {table}"):
                require(db.execute(f"SELECT * FROM {table} WHERE {column}=?",(row[0],)).fetchone()==row,
                        "Modified original "+table)
        histogram=Counter()
        edges=[]
        mixed=Counter()
        for table in ("matches","two_view_geometries"):
            extra=set()
            for pid,n,c,blob in db.execute(f"SELECT pair_id,rows,cols,data FROM {table}"):
                i,j=divmod(pid,base.PAIR_FACTOR)
                if byid[i] in ORIGINALS and byid[j] in ORIGINALS:
                    continue
                gap=abs(rank[byid[i]]-rank[byid[j]])
                require(0<gap<=OVERLAP and c==2 and len(blob or b"")==8*n,"Bridge pair")
                extra.add(pid)
                if n:
                    xy=np.frombuffer(blob,dtype="<u4").reshape(-1,2)
                    require(xy[:,0].max()<sizes[i] and xy[:,1].max()<sizes[j],"Match index")
                if table=="two_view_geometries":
                    histogram[gap]+=1
                    if n>=15:
                        mixed["linked_original" if byid[i] in ORIGINALS or byid[j] in ORIGINALS else "bridge"]+=1
                        edges.append((i,j,n))
            if table=="matches":
                expected=extra
            else:
                require(expected==extra,"Geometric verification coverage")
        must=sum(1 for i,x in enumerate(names) for y in names[i+1:i+OVERLAP]
                 if x not in ORIGINALS or y not in ORIGINALS)
        require((len(extra)>=must and sum(histogram[k] for k in range(1,OVERLAP))==must if matched else not extra),"Missing temporal pairs")
        all_edges=[(*divmod(pid,base.PAIR_FACTOR),n) for pid,n in
                   db.execute("SELECT pair_id,rows FROM two_view_geometries WHERE rows>=15")]
        components={}
        for threshold in (15,30,50):
            parent={i:i for i in byid}
            def root(i):
                while parent[i]!=i:
                    parent[i]=parent[parent[i]]
                    i=parent[i]
                return i
            for i,j,n in all_edges:
                if n>=threshold:
                    parent[root(i)]=root(j)
            components[threshold]=Counter(root(i) for i,n in byid.items() if n in ORIGINALS).most_common(1)[0][1]
        return dict(bridge_features=sum(sizes[i] for i,n in byid.items() if n not in ORIGINALS),
                    bridge_min=min(sizes[i] for i,n in byid.items() if n not in ORIGINALS),
                    added_pairs=len(extra),gaps=dict(histogram),added_verified=dict(mixed),
                    largest_by_original_count=components,verified_inliers=sum(n for _,_,n in edges))


def options(stages):
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=stages)
    for key in ("wheel","original","prepared","prior","export","out","source"):
        cli.add_argument("--"+key,type=Path,required=key!="source")
    cli.add_argument("--export-sha",required=True)
    cli.add_argument("--source-sha")
    return cli.parse_args()


def main(a):
    start=monotonic()
    pc=init(a)
    names,lens=inventory(a)
    file=a.out/"training.db"
    script=digest(Path(__file__))
    if a.stage=="features":
        extract(pc,a,names,lens,file)
    else:
        report=a.source/"report.json"
        require(digest(report)==a.source_sha,"Feature report")
        r=json.loads(report.read_bytes())
        require(r["status"]=="PASS" and r["script"]==script and r["stage"]=="features"
                and r["export"]==a.export_sha,"Feature lineage")
        shutil.copyfile(a.source/"training.db",file)
        require(digest(file)==r["database"],"Feature clone")
        match(pc,file,names)
    graph=verify(a.original,file,names,a.stage=="bridge")
    require(digest(a.original)==EXHAUSTIVE,"Original mutation")
    first.limits(a.out)
    write_stage(a.out/"report.json",stage=a.stage,status="PASS",script=script,export=a.export_sha,
                source=a.source_sha,prior=PRIOR,database=digest(file),original=EXHAUSTIVE,graph=graph,
                count=len(names),originals=286,bridges=857,test_reads=0,threads=3,gpu=False,seed=17,
                elapsed=monotonic()-start,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    main(options(["features","bridge"]))
