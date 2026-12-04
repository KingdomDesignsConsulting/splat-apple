"""Source-only fixed-population M4 training experiment."""
from math import ceil

import mlx.core as mx

from mlx_gs.renderer.projected_metal import composite
from mlx_gs.renderer.rasterizer import TILE_SIZE, _get_tile_interactions_impl
from mlx_gs.renderer.renderer import _render_stage1
from mlx_gs.training.losses import d_ssim_loss, l1_loss

FIELDS = ("means","scales","quaternions","opacities","sh_coeffs")
RATES = (.00016,.005,.001,.05,.0025)


def project(params, camera):
    return _render_stage1(params,{k:getattr(camera,k) for k in ("W","H","fx","fy","cx","cy","W2C")})


def inverse(cov):
    a,b,c,d = cov[:,0,0],cov[:,0,1],cov[:,1,0],cov[:,1,1]
    return mx.stack([d,-b,-c,a],axis=1).reshape(-1,2,2) / mx.maximum(a*d-b*c,1e-6)[:,None,None]


def tile_plan(means, radii, visible, depths, height, width):
    count = ceil(width/TILE_SIZE)*ceil(height/TILE_SIZE)
    if not (0 < height <= 1024 and 0 < width <= 1024) or means.shape[0]*count>2_000_000:
        raise ValueError("Training fixture exceeds the experimental interaction budget")
    if means.shape[0]:
        tile_ids,ids = _get_tile_interactions_impl(means,radii,visible,depths,height,width,TILE_SIZE)
        tile_ids,ids = tile_ids.astype(mx.int32),ids.astype(mx.int32)
    else:
        tile_ids = ids = mx.array([],dtype=mx.int32)
    counts = mx.zeros((count,),dtype=mx.int32)
    if ids.size:
        counts = counts.at[tile_ids].add(mx.ones_like(tile_ids))
    offsets = mx.concatenate([mx.zeros((1,),dtype=mx.int32),mx.cumsum(counts)])
    return mx.stop_gradient(ids),mx.stop_gradient(offsets)


def render(params,camera,background=None):
    """Render bounded float32 fields with fixed cameras and a first-order VJP."""
    if not 0 < camera.H <= 1024 or not 0 < camera.W <= 1024:
        raise ValueError("Training image dimensions exceed the experimental limit")
    n=params["means"].shape[0]
    shapes=((n,3),(n,3),(n,4),(n,1),(n,1,3))
    if set(params)!=set(FIELDS) or any(params[k].shape!=shape or params[k].dtype!=mx.float32
                                       for k,shape in zip(FIELDS,shapes)):
        raise ValueError("Training renderer requires five float32 parameter arrays and SH degree zero")
    if background is None:
        background=mx.zeros((3,),dtype=mx.float32)
    if not n:
        return mx.broadcast_to(background,(camera.H,camera.W,3))+sum(mx.sum(x) for x in params.values())*0
    means,cov,radii,visible,depths,colors=project(params,camera)
    ids,offsets=tile_plan(means,radii,visible,depths,camera.H,camera.W)
    return composite(means,inverse(cov),mx.sigmoid(params["opacities"]),colors,ids,offsets,
                     background,camera.H,camera.W,TILE_SIZE)


def loss_for(image,target):
    return .8*l1_loss(image,target)+.2*d_ssim_loss(image,target)


def training_step(params,optimizers,target,camera):
    """Return new parameters and loss using the existing MLX Adam implementation."""
    def objective(p):
        image=render(p,camera)
        return loss_for(image,target),image
    (loss,image),gradients=mx.value_and_grad(objective)(params)
    updated={name:optimizers[name].apply_gradients({name:gradients[name]}, {name:params[name]})[name]
             for name in FIELDS}
    return updated,loss,image,gradients
