"""Complete P657 pair graph on CPU, preserving all sequential evidence."""
import argparse
from pathlib import Path
import os
import resource
import shutil
import signal
import sqlite3
from time import monotonic
import living657 as first
from living657 import require,base,digest,write_stage

RUNNER="7e43a3e2cd3a9bb0cab7f1c5e622f143c4e82c912daa7ccb116cda24675411fa"
PREP="af6dbee79b3580b3fb662d7d73b48f207c9f16922481e2b9639c82f0e42675a9"
MATCH="ae417cc9666acb7d7435c7dfe83aee76f0dde963d498b2d2a7213b549949c97f"
FILE="77b150d90d43e0aafed3d3ec721b3ded08ec10060ea677466b42b552de4b1ab8"


def read(path):
    return sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)


def validate(np,source,target):
    with read(source) as old,read(target) as db:
        tables=lambda x:{k for k, in x.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        pairs={"matches","two_view_geometries"}
        require(tables(old)==tables(db),"Schema drift")
        for table in tables(db)-pairs:
            require(table.replace("_","").isalnum(),"Table name")
            sql=f"SELECT * FROM {table} ORDER BY rowid"
            require(all(a==b for a,b in zip(old.execute(sql),db.execute(sql),strict=True)),table)
        sizes=dict(db.execute("SELECT image_id, rows FROM keypoints"))
        all_ids={a*base.PAIR_FACTOR+b for a in sizes for b in sizes if a<b}
        require(len(sizes)==286 and len(all_ids)==40755,"Coverage")
        for table in pairs:
            query=f"SELECT * FROM {table} WHERE pair_id=?"
            count=0
            for row in old.execute(f"SELECT * FROM {table}"):
                require(db.execute(query,(row[0],)).fetchone()==row,"Pair changed")
                count+=1
            require(count==2063,"Sequential inventory")
            remaining=all_ids.copy()
            for pair,n,cols,blob in db.execute(f"SELECT pair_id,rows,cols,data FROM {table}"):
                remaining.remove(pair)
                require(n>=0 and cols==2 and len(blob or b"")==n*8,"Match shape")
                if n:
                    a,b=divmod(pair,base.PAIR_FACTOR)
                    ix=np.frombuffer(blob,dtype="<u4").reshape(n,2)
                    require(ix[:,0].max()<sizes[a] and ix[:,1].max()<sizes[b],"Match index")
            require(not remaining,"Missing pairs")


def main(a):
    os.umask(0o077)
    signal.alarm(1790)
    start=monotonic()
    out=a.out.resolve()
    out.mkdir(mode=0o700)
    first.limits(out)
    require(digest(Path(first.__file__))==RUNNER and digest(Path(base.__file__))==first.LEGACY,"Helper")
    require(os.environ.get("OMP_NUM_THREADS")=="3" and all(os.environ.get(k)=="1"
            for k in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS")),"Threads")
    base.authenticate_pycolmap(a.wheel)
    import numpy as np
    import pycolmap as pc
    require(pc.__version__=="3.13.0" and not pc.has_cuda,"CPU runtime")
    pc.set_random_seed(first.SEED)
    if a.stage=="exhaustive":
        parent=first.authenticated(a.match,MATCH,"match")
        source=a.match/"training.db"
        require(parent["prepared"]==PREP and digest(source)==parent["database"]==FILE,"Input pin")
        target=out/"training.db"
        shutil.copyfile(source,target)
        require(digest(target)==FILE,"Copy pin")
        pc.match_exhaustive(str(target),matching_options=pc.FeatureMatchingOptions(num_threads=3,use_gpu=False),
                            pairing_options=pc.ExhaustivePairingOptions(block_size=32),device=pc.Device.cpu)
        validate(np,source,target)
        require(digest(source)==FILE,"Parent changed")
        result=dict(database=digest(target),graph=first.graph(target),retained=2063,additional=38692)
    else:
        parent=a.match/"report.json"
        require(digest(parent)==a.match_sha,"Exhaustive pin")
        r=first.json.loads(parent.read_bytes())
        require(r["stage"]=="exhaustive" and r["status"]=="PASS" and r["script"]==digest(Path(__file__))
                and r["sequential"]==MATCH and r["input"]==first.SET,"Exhaustive lineage")
        first.authenticated(a.prepared,PREP,"prepare")
        images=(a.prepared/"images").resolve()
        first.check_set(images)
        require(sorted(x.name for x in images.iterdir())==first.NAMES,"Extra images")
        result=first.mapping(pc,np,images,a.match/"training.db",r["database"],out)
        first.check_set(images)
        result["match"]=a.match_sha
    first.limits(out)
    write_stage(out/"report.json",status="PASS",stage=a.stage,script=digest(Path(__file__)),
                helper=RUNNER,wheel=base.WHEEL_SHA256,input=first.SET,prepared=PREP,sequential=MATCH,
                threads=3,gpu=False,seed=first.SEED,test_reads=0,elapsed=monotonic()-start,
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["exhaustive","mapfull"])
    parser.add_argument("--wheel",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--prepared",type=Path)
    parser.add_argument("--match",type=Path,required=True)
    parser.add_argument("--match-sha")
    main(parser.parse_args())

