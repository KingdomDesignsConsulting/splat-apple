import numpy as np
import pycolmap
for name,base in [('fern','data/nerf_llff_data/fern'),('bonsai','Scenes/360_v2/bonsai')]:
    scene=pycolmap.Reconstruction(base+'/sparse/0')
    rows=sorted(scene.images.values(),key=lambda i:i.name)
    sel=[rows[round(j*(len(rows)-1)/19)].image_id for j in range(20)]
    dev=set(sel[3::4]); train=set(sel)-dev
    obs=np.zeros(3,int); other=set(); xyz={k:v.xyz.copy() for k,v in scene.points3D.items()}
    errs=[]
    for i in rows:
        group=0 if i.image_id in train else 1 if i.image_id in dev else 2
        good=[e for e in i.points2D if e.has_point3D()]
        obs[group]+=len(good)
        ids=[e.point3D_id for e in good]
        if group!=0: other.update(ids)
        cam=scene.camera(i.camera_id); p=i.cam_from_world()*np.array([xyz[k] for k in ids])
        ideal=cam.img_from_cam(p); legacy=p[:,:2]/p[:,2:]*[cam.focal_length_x,cam.focal_length_y]+[cam.width/2,cam.height/2]
        obsxy=np.array([e.xy for e in good]); ratio=[256/cam.width,192/cam.height]
        errs.append(np.stack([np.linalg.norm((v-obsxy)*ratio,axis=1) for v in [ideal,legacy]]))
    print(name,obs,scene.num_points3D()-len(other),np.percentile(np.concatenate(errs,axis=1),[50,95],axis=1).tolist(),flush=True)
