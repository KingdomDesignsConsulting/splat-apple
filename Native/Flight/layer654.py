"""P654 Kitchen layer audit, no model changes. Run from Phases/active."""
import argparse
import os
import resource
import signal
import subprocess
from time import monotonic
from pathlib import Path
from PIL import ImageDraw
import allocation653 as q
from allocation653 import z,rim,s,p,fit,np,Image,W,H,check,pin,digest,budget

KERNEL="35274585b514543578b3022e2886cece31d35c77597d1d7a0ff2ad71504cea83"
CARD="e7487fff2541a706fb29e5445d6316e82fb050c77a0f5325a2cb9c0e015eca80"
# Interior polygons on P566's 1024 by 576 centered grid.
POLY={
    "body":[(387,111),(422,146),(454,163),(494,183),(563,141),(598,137),(625,232),
            (629,279),(563,348),(529,317),(471,363),(379,239),(357,181)],
    "bucket":[(550,406),(706,306),(722,382),(585,483)],
    "wood_left":[(24,242),(114,118),(211,130),(178,276),(73,500),(24,522)],
    "wood_right":[(751,298),(991,326),(990,417),(756,362)],
    "mat_near":[(236,335),(375,349),(425,528),(172,528)],
    "mat_far":[(672,52),(799,47),(949,158),(974,250),(681,235)]}


def pixels():
    canvas=Image.new("L",(1024,576))
    draw=ImageDraw.Draw(canvas)
    for k,poly in enumerate(POLY.values(),1):
        draw.polygon(poly,k)
    labels=np.asarray(canvas)
    y,x=np.nonzero(labels)
    return np.column_stack((x,y)),labels[y,x]


def reference(geom,i,query):
    xyz,poses,tracks,counts=geom
    ids=tracks[i]
    uv,zv=z.s.project(poses[i],xyz[ids])
    ok=(counts[ids]>=3)&(zv>.04)&(zv<100)&(uv>=0).all(1)&(uv<[1024,576]).all(1)
    fitmask=ok&(ids%5!=0)
    held=ok&(ids%5==0)
    check(fitmask.sum()>=4 and held.sum()>0,"Track coverage")
    dist,index=z.s.cKDTree(uv[fitmask]).query(query,k=4)
    depths=zv[fitmask][index]
    mid=np.median(depths[:,:3],axis=1)
    # A fourth track close to the neighborhood but far in depth flags a possible occluder.
    cross=(dist[:,3]<=1.5*np.maximum(dist[:,2],3))&(np.abs(depths[:,3]-mid)>.06*mid)
    stable=(dist[:,2]<=48)&(np.ptp(depths[:,:3],axis=1)<=.06*mid)&~cross
    d,j=z.s.cKDTree(uv[held]).query(query)
    witness=(d<=48)&(np.abs(zv[held][j]-mid)<=.04*mid)
    return mid,stable,witness,ids[held][j]


def observe(exe,packet,queries,width,height):
    blob=queries.astype("<f8").tobytes()+packet.astype("<f8").tobytes()
    run=subprocess.run([exe,str(width),str(height),str(len(queries))],input=blob,
                       capture_output=True,timeout=60,check=True)
    n=width*height*3
    check(len(run.stdout)==n+len(queries)*17*8,"Layout")
    values=np.frombuffer(run.stdout,"<f8",offset=n).reshape(-1,17)
    check(np.isfinite(values).all() and np.allclose(values[:,:5].sum(1),1,atol=1e-10,rtol=0),"Mass")
    return run.stdout[:n],values,int(run.stderr)


def build(out):
    src=p.ROOT/"layer654.cpp"
    pin(src,KERNEL)
    exe=out/"layer"
    subprocess.run(["/usr/bin/clang++","-std=c++17","-O3","-ffp-contract=off",src,"-o",exe],
                   timeout=60,check=True)
    test=np.array([[0,0,1,0,1,1,1,1,0,0,.5,k,d] for k,d in [(330001,4),(1,2),(2,1),(3,.5)]])
    _,v,_=observe(exe,test,np.array([[0,1]]),1,1)
    check(np.allclose(v[0,:6],[.0625,.5,.25,.125,.0625,.5]),"Synthetic layers")
    check(np.allclose(v[0,[8,11,14]],255*np.array([.5,.25,.1875])),"Synthetic colors")
    return exe


def render(i,a,grid,queries,exe,history):
    pose,raw=p.target(grid,i)
    cam=pose.copy()
    cam[12:14]*=W/1024
    cam[14:]=(cam[14:]+.5-[512,len(raw)/2])*(W/1024)+[W/2-.5,H/2-.5]
    info,_,_=q.allocate(a,cam)
    packet,area,scale=info
    xyz=(a[:,:3]-cam[9:12])@cam[:9].reshape(3,3).T
    ids=np.flatnonzero((xyz[:,2]>.01)&(a[:,7]>=1/255))
    ids=ids[np.argsort(-xyz[ids,2],kind="stable")]
    uv,cov,rgba=s.projected(a,cam)
    sigma=np.sqrt(cov[:,[0,2]])
    extent=np.minimum(np.minimum(128,3.33*sigma),
        (np.sqrt(np.maximum(0,2*np.log(255*rgba[:,3:4])))+.0001)*sigma+.015625)
    ids=ids[((uv+extent>=0)&(uv-extent<=(W-1,H-1))).all(1)]
    check(np.array_equal(a[ids,4:8],packet[:,7:]),"Row order")
    rgb,weights,boxes=observe(exe,np.column_stack((packet,ids,xyz[ids,2])),queries,W,H)
    original,proof=rim.render(q.BASE/"smooth","clipped",info)
    check(rgb==original.tobytes() and boxes==proof["boxes"],"P611 pixel replay")
    if i==49:
        entry,=[x for x in history["records"] if (x["scene"],x["view"],x["arm"])==("kitchen",49,"clipped")]
        file=q.BASE/"kitchen-49-clipped.png"
        pin(file,entry["png"])
        check(Image.open(file).tobytes()==rgb,"Historical replay")
    return weights,proof


def summary(values,target):
    if len(values)==0:
        return dict(n=0)
    v=values
    rear=v[:,3]+v[:,4]
    contribution=v[:,14:17]
    continuous=v[:,8:11]+v[:,11:14]+contribution
    # Replace only the visible rear contribution with the surface's average color.
    # This is a conditional residual projection and does not modify the model.
    eligible=(v[:,2]>=.10)&(v[:,1]<=.10)&(rear>=.10)
    surface=v[eligible,11:14]/v[eligible,2:3]
    shift=contribution[eligible]-rear[eligible,None]*surface
    residual=continuous[eligible]-target[eligible]
    paired=None
    if eligible.any():
        paired=dict(n=int(eligible.sum()),parent=float(np.abs(residual).mean()),
                substitute=float(np.abs(residual-shift).mean()),
                agreement=float(((residual*shift).sum(1)>0).mean()),
                surface_rgb=surface.mean(0).tolist(),
                rear_rgb=(contribution[eligible]/rear[eligible,None]).mean(0).tolist())
    return dict(n=len(v),means=v[:,:8].mean(0).tolist(),total_alpha=float(1-v[:,0].mean()),
                rear10=float((rear>=.10).mean()),rear25=float((rear>=.25).mean()),
                low_surface=float((v[:,5]<.90).mean()),paired=paired)


def audit(i,geom,grid,a,exe,history,source,out):
    xyz,poses,tracks,counts=geom
    if i==49:
        uv,labels=pixels()
        expected=None
    else:
        points,labels=source
        uv,expected=z.s.project(poses[i],points)
    hd=np.rint((uv+.5)*(W/1024)-.5).astype(int)
    inside=(hd>=0).all(1)&(hd<[W,H]).all(1)
    if expected is not None:
        inside&=expected>.04
    flat=hd[:,1]*W+hd[:,0]
    _,unique=np.unique(flat[inside],return_index=True)
    chosen=np.flatnonzero(inside)[unique]
    labels=labels[chosen]
    xy=(hd[chosen]+.5)*(1024/W)-.5
    d,stable,held,witness=reference(geom,i,xy)
    keep=stable&held
    if expected is not None:
        keep&=np.abs(d-expected[chosen])<=.05*expected[chosen]
    accepted=labels[keep]
    points=z.s.points(poses[i],xy[keep],d[keep])
    queries=np.column_stack((flat[chosen][keep],d[keep]))
    check(0<len(queries)<=330000,"No stable queries")
    values,proof=render(i,a,grid,queries,exe,history)
    _,raw=p.target(grid,i)
    # Evaluate native HD centers against the matching bilinear training samples.
    target=fit.sample(raw,xy[keep]+[0,(len(raw)-576)/2])
    if i==49:
        card=fit.DATA/"phase615-visual-reference/Kitchen-2.png"
        pin(card,CARD)
        check(np.array_equal(np.asarray(Image.open(card))[46:622,:1024,:3],raw[96:672]),"Photo crosswalk")
    stats={}
    for k,name in enumerate(POLY,1):
        select=labels==k
        rows=accepted==k
        stats[name]=dict(projected=int(select.sum()),stable=int((select&stable).sum()),
                         distinct_witnesses=len(np.unique(witness[keep][rows])),
                         **summary(values[rows],target[rows]))
    file=out/f"layers-{i}.npz"
    np.savez_compressed(file,queries=queries,labels=accepted,values=values,
                        witness=witness[keep],points=points,target=target)
    return dict(camera=i,regions=stats,proof=proof,maps=digest(file)),(points,accepted)


def main(out):
    signal.alarm(180)
    start=monotonic()
    os.umask(0o077)
    out.mkdir(mode=0o700)
    budget(out)
    for path,value in [(Path(q.__file__),"fad5d6f625a245277bc81cf7bfcd83d81f788003fb2f68040a59359c24ea6404"),
                       (Path(z.__file__),"426eded7bd46ca39e3d91b926ef8a5eb7aabb49ca50880c553cc06eb263aa459"),
                       (Path(rim.__file__),"4ed71f27115d4c4796737d031761d5ce15ac3907e0ff5df9a82f67712212ca58"),
                       (Path(z.h.__file__),z.SOURCE)]:
        pin(path,value)
    z.h.verify()
    exe=build(out)
    history=z.m.read(q.BASE/"report.json",q.HIST)
    pin(q.BASE/"smooth",history["binary"])
    rc=z.m.read(s.RC/"report.json",s.RC_PIN)
    entry,=[x for x in rc["scenes"] if x["scene"]=="kitchen"]
    path=s.RC/"kitchen.bin"
    pin(path,entry["binary"])
    a=np.fromfile(path,"<f4").reshape(350000,16)
    p.validate(a)
    grid=p.inputs("kitchen",1024)
    geom=z.h.geometry("kitchen")
    pose=geom[1]
    nearest=sorted((np.linalg.norm(pose[i,9:12]-pose[49,9:12]),i) for i in z.s.TRAIN
                   if i!=49 and pose[i,6:9]@pose[49,6:9]>.9)
    views=[49]+[i for _,i in nearest[:2]]
    check(len(set(views))==3,"Neighbors")
    results=[]
    source=None
    for i in views:
        row,data=audit(i,geom,grid,a,exe,history,source,out)
        if i==49:
            source=data
        results.append(row)
        print(i,[(k,v["n"]) for k,v in row["regions"].items()],flush=True)
        budget(out)
    check(sum(f.stat().st_size for f in out.iterdir())<128<<20,"Output limit")
    fit.write(out/"report.json",dict(status="PASS",script=digest(Path(__file__)),cpp=KERNEL,
              binary=digest(exe),rc=s.RC_PIN,pack=p.PACK_SHA,history=q.HIST,card=CARD,
              results=results,regions=POLY,elapsed=monotonic()-start,
              rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              means=["uncovered","front","surface","rear_local","shell","surface_alpha","broad_rear","broad_shell"],
              prepared_reads=6,raw_reads=0,dev_reads=0,final_reads=0,
              scope="Kitchen visible tracked sites only. Rear appearance is not semantic floor identification."))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    main(cli.parse_args().out)

