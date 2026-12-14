"""Phase 570. Read-only matched comparisons on four training views. Requires pinned reports."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean

BASE = "c2c4b9fc9151e8c5f08fc5c95628c344d48b2878e2746b67520daab4ba1287c5"
PACK = "52d818623b6a17e8a2df02678296136b78f80164b7d136374460ecc657bdb77b"
CONTROL = "141bd5473c31ceb54dbf71489cb9c2a9ff40ad18a79a6924c2eaf7a67f7aabfd"
SCRIPT = "7c502d3f053dc7e704ab6bdc63d0f988cdc06c50de7ffaf70154d2aed44b5f4a"
ORIGINAL = "2e160845595349c4d5de67ceff20a38157a427e2488d8426b879f454430fe8cd"


def check(ok):
    if not ok:
        raise ValueError("Progressive receipt or artifact mismatch")


def read(path, pin):
    check(path.is_file() and not path.is_symlink())
    b = path.read_bytes()
    check(sha256(b).hexdigest()==pin)
    return b


def verify(path, pin, width, parent):
    path = Path(path)
    data = json.loads(read(path,pin))
    epoch = 3 if not width else 4 if parent==BASE else 5
    check(data["status"]=="PASS" and data["width"]==width and data["parent"]==parent and
          data["pack"]==PACK and data["source"]==(SCRIPT if width else ORIGINAL) and
          data["dev_reads"]==data["final_reads"]==0 and data["epoch"]==epoch and
          data["steps"]==len(data["order"])==(255 if width else 0) and
          sorted(data["order"])==list(range(data["steps"])) and 0<data["conservative_peak_rss"]<=13<<30)
    if width:
        check(data["passes"]==2 and data["work_limit_per_pass"]==48000000 and
              (data["validation"]==CONTROL if width!=384 else pin==CONTROL))
    out = {}
    for scene,views in (("room",[138,168]),("kitchen",[90,49])):
        item, = [entry for entry in data["scenes"] if entry["scene"]==scene]
        check(item["rows"]==350000 and item["train_targets"]==255 and item["score_reads"]==4 and
              item["raw_reads"]==item["dev_reads"]==item["final_reads"]==0 and
              item["optimization_reads"]==len(item["rays"])==data["steps"])
        check(len(read(path.parent/(scene+".bin"),item["binary"]))==350000*64)
        read(path.parent/(scene+".json"),item["cameras"])
        if width:
            check(list(map(int,(path.parent/(scene+".rays")).read_text().splitlines()))==item["rays"]
                  and 0<min(item["rays"])<=max(item["rays"])<=48000000)
        scores = item["scores"]
        check([(s["width"],s["view"]) for s in scores]==[(w,i) for w in (640,1024) for i in views])
        for s in scores:
            read(path.parent/f"{scene}-{s['view']}-{s['width']}.png",s["png"])
            check(s["scene"]==scene and 0<s["clip_scale"]<=1 and 0<s["coverage"]<=1)
            out[scene,s["width"],s["view"]] = s
    return data,out


def summary(a,b):
    out = []
    for scene in ("room","kitchen"):
        for grid in (640,1024):
            x,y = [[r for (s,w,_),r in group.items() if s==scene and w==grid] for group in (a,b)]
            check(len(x)==len(y)==2 and all(i[k]==j[k] for i,j in zip(x,y) for k in ("lens","target","view")))
            metrics = {}
            for key in ("psnr","ssim","mae","clip_scale","coverage"):
                start,end = (mean(r[key] for r in side) for side in (x,y))
                metrics[key] = dict(start=start,end=end,delta=end-start)
            out.append(dict(scene=scene,grid=grid,mean=metrics,
                            psnr_changes=[j["psnr"]-i["psnr"] for i,j in zip(x,y)]))
    return out


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--report",nargs=2,action="append",required=True,metavar=("PATH","SHA"))
    ap.add_argument("--out",type=Path,required=True)
    args = ap.parse_args()
    os.umask(0o077)
    check(len(args.report) in (3,5))
    ids = [pin for path,pin in args.report]
    models = [verify(path,pin,w,BASE if i<3 else ids[2])
              for i,((path,pin),w) in enumerate(zip(args.report,[0,384,640,640,1024]))]
    pairs = [(0,1),(0,2),(1,2)]
    if len(models)==5:
        pairs.extend([(2,3),(2,4),(3,4),(0,4)])
    rows = []
    for i,j in pairs:
        if (i,j) in ((1,2),(3,4)):
            check(all(models[i][0][k]==models[j][0][k] for k in ("order","parent","learner","sources")))
        rows.append(dict(control=i,candidate=j,results=summary(models[i][1],models[j][1])))
    with args.out.open("x") as f:
        json.dump(dict(status="PASS",scope="Training cameras, arithmetic means across two views per scene",
                       inputs=ids,pairs=rows),f,allow_nan=False,indent=2)

