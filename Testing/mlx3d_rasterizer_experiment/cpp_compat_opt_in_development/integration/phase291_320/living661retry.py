"""Isolate the SQLite writers for the 661 matching stage on a fresh 662 clone."""
from pathlib import Path
import sqlite3
import subprocess
import sys
import living661 as original
from living661 import digest,require,write_stage

SOURCE="d3e8776e7a1a3aad55e41089301a408dc14bcbddddf2e2978b80629c31daf31b"


def rename(file,changes):
    # A connection context only commits. Close explicitly before opening a
    # different SQLite runtime or performing an immutable snapshot read.
    db=sqlite3.connect(file)
    try:
        require(db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]==0,"Checkpoint")
        require(db.execute("PRAGMA journal_mode=DELETE").fetchone()==("delete",),"Journal")
        count=db.executemany("UPDATE images SET name=? WHERE name=?",changes).rowcount
        require(count==len(changes),"Alias population")
        db.commit()
    finally:
        db.close()
    require(all(not Path(str(file)+suffix).exists() for suffix in ("-shm","-wal","-journal")),"Journal residue")
    with original.read(file) as check:
        require({n for n, in check.execute("SELECT name FROM images")}=={n for n,_ in changes},"Names")
    check.close()


def worker(role,file,order,old):
    import json
    names=json.loads(order.read_bytes())
    pairs=[(f"Ordered_{i:06d}.jpg",n) for i,n in enumerate(names)]
    if role=="alias":
        require(original.verify(old,file,names,False)["added_pairs"]==0,"Original graph")
        rename(file,pairs)
    elif role=="match":
        import pycolmap as pc
        require(pc.__version__=="3.13.0" and not pc.has_cuda,"CPU runtime")
        pc.set_random_seed(17)
        options=pc.FeatureMatchingOptions(num_threads=3,use_gpu=False)
        pairing=pc.SequentialPairingOptions(overlap=original.OVERLAP,quadratic_overlap=False,
                                         loop_detection=False,expand_rig_images=False,num_threads=3)
        pc.match_sequential(str(file),matching_options=options,pairing_options=pairing,device=pc.Device.cpu)
    else:
        require(role=="restore","Unexpected stage")
        rename(file,[(n,v) for v,n in pairs])


def match(pc,file,names):
    import json
    order=file.parent/"order.json"
    with order.open("x") as f:
        json.dump(names,f)
    for role in ("alias","match","restore"):
        subprocess.run([sys.executable,"-BsP",__file__,"--worker",role,file,order,args.original],
                       check=True,timeout=480)


def receipt(path,**kw):
    helper=kw.pop("script")
    require(helper==SOURCE,"Helper pin")
    write_stage(path,script=digest(Path(__file__)),helper=helper,**kw)


if __name__=="__main__":
    require(digest(Path(original.__file__))==SOURCE,"Implementation pin")
    if sys.argv[1]=="--worker":
        worker(sys.argv[2],*map(Path,sys.argv[3:]))
    else:
        args=original.options(["bridge"])
        original.match=match
        original.write_stage=receipt
        original.main(args)
