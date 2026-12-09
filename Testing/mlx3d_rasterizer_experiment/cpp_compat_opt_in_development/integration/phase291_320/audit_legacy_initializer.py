import sys, struct, hashlib, json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
root=Path.cwd()
active=root/'Phases/active'
i=active/'Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration'
sys.path.insert(0,str(i))
from phase166_scene_inputs import colmap,view
cfg=json.loads((i/'phase166_scene_manifest.json').read_text())
for scene,folder in [('fern',root/'data/nerf_llff_data/fern'),('bonsai',root/'Scenes/360_v2/bonsai')]:
    sparse=folder/'sparse/0'
    rows=colmap(sparse)
    rows=[rows[round(j*(len(rows)-1)/19)] for j in range(20)]
    train=[r for j,r in enumerate(rows) if j%4!=3]
    tids={r['id'] for r in train}
    hids={r['id'] for r in rows}-tids
    coords,counts=[],[]
    record=struct.Struct('<QdddBBBdQ')
    with (sparse/'points3D.bin').open('rb') as f:
        n,=struct.unpack('<Q',f.read(8))
        for _ in range(n):
            point=record.unpack(f.read(record.size))
            obs=set(np.frombuffer(f.read(8*point[-1]),dtype='<i4')[::2])
            coords.append(point[1:4]);counts.append((len(obs&tids),len(obs&hids),len(obs-tids)))
    counts=np.asarray(counts)
    xyz=((np.asarray(coords,dtype=np.float32)-np.array(cfg[scene]['centroid']))*cfg[scene]['scale']).astype(np.float32)
    mask=np.zeros(n,dtype=bool)
    for row in train:
        c=view(row,cfg[scene],256,192,np,np); p=xyz@c.W2C[:3,:3].T+c.W2C[:3,3];z=np.maximum(p[:,2],.01)
        x=c.fx*p[:,0]/z+c.cx;y=c.fy*p[:,1]/z+c.cy
        mask|=(p[:,2]>.1)&(x>=0)&(x<256)&(y>=0)&(y<192)
    pool=np.flatnonzero(mask)
    for b in (0,1):
        seed=20401+int(scene=='bonsai')+b
        chosen=np.sort(np.random.default_rng(seed).choice(pool,4096,replace=False)); p=xyz[chosen]
        sha=hashlib.sha256(repr((p.shape,p.dtype.str)).encode()+p.tobytes()).hexdigest()
        receipt=next((active/'results/phase261-290/phase262-real-1_artifacts').glob(f'real_{scene}_4096x256x192_{b}_dynamic-frozen.json'))
        match=sha == json.loads(receipt.read_text())["result"]["asset"]["selected_cloud"]
        if not match:
            raise ValueError("Legacy selected cloud digest differs")
        nn=cKDTree(p).query(p,k=2)[0][:,1]
        print(scene,seed,'points',n,'pool',len(pool),'receipt match',match,sha,'zero training obs',sum(counts[chosen,0]==0),'at least 2 training obs',sum(counts[chosen,0]>=2),'held track',sum(counts[chosen,1]>0),'other track',sum(counts[chosen,2]>0),'nn .1 .5 .9',np.quantile(nn,[.1,.5,.9]),'clamp upper',sum(.9*nn>=.075),'lower',sum(.9*nn<=.003))
