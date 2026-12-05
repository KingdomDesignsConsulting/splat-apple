"""Experimental exact tile expansion with one size read and an actual-list limit."""
from functools import lru_cache

import mlx.core as mx

from mlx_gs.renderer.projected_metal import composite
from mlx_gs.renderer.rasterizer import TILE_SIZE
from mlx_gs.training.differentiable import FIELDS, inverse, project


MAX_INTERACTIONS=2_000_000
MAX_POINTS=100_000


@lru_cache(maxsize=1)
def expansion():
    return mx.fast.metal_kernel(
        "splat_bounded_training_tiles",["ends","left","top","span","spec"],["tiles","gaussians"],
        """
        uint g=thread_position_in_grid.x;
        if (g>=spec[0]) return;
        int first=g ? ends[g-1] : 0;
        int last=ends[g];
        for (int i=first; i<last; ++i) {
            int relative=i-first;
            tiles[i]=(top[g]+relative/span[g])*spec[1]+left[g]+relative%span[g];
            gaussians[i]=int(g);
        }
        """,
    )


def tile_plan(means,radii,visible,depths,height,width):
    n=means.shape[0]
    if not (0<height<=1024 and 0<width<=1024 and n<=MAX_POINTS):
        raise ValueError("Experimental population or image dimensions exceed bounds")
    cols=(width+TILE_SIZE-1)//TILE_SIZE
    rows=(height+TILE_SIZE-1)//TILE_SIZE
    tiles=cols*rows
    if not n:
        return mx.array([],dtype=mx.int32),mx.zeros((tiles+1,),dtype=mx.int32)
    def edge(axis,sign,limit):
        return mx.clip(mx.floor((means[:,axis]+sign*radii)/TILE_SIZE).astype(mx.int32),0,limit-1)
    left,right=edge(0,-1,cols),edge(0,1,cols)
    top,bottom=edge(1,-1,rows),edge(1,1,rows)
    nx=right-left+1
    counts=nx*(bottom-top+1)*visible.astype(mx.int32)
    ends=mx.cumsum(counts)
    total=int(ends[-1].item())
    if not 0<=total<=MAX_INTERACTIONS:
        raise MemoryError("Actual training tile list exceeds the two-million interaction budget")
    if total==0:
        return mx.array([],dtype=mx.int32),mx.zeros((tiles+1,),dtype=mx.int32)
    tile_ids,gaussian_ids=expansion()(inputs=[ends,left,top,nx,mx.array([n,cols],dtype=mx.int32)],
                    output_shapes=[(total,)]*2,output_dtypes=[mx.int32]*2,
                    grid=(n,1,1),threadgroup=(min(n,128),1,1))
    z_min,z_max=mx.min(depths),mx.max(depths)
    depth_quant=((depths[gaussian_ids]-z_min)/(z_max-z_min+1e-6)*0xFFFFFFFF).astype(mx.uint64)
    indices=mx.argsort((tile_ids.astype(mx.uint64)<<32)|depth_quant)
    per_tile=mx.zeros((tiles,),dtype=mx.int32).at[tile_ids].add(mx.ones_like(tile_ids))
    offsets=mx.concatenate([mx.zeros((1,),dtype=mx.int32),mx.cumsum(per_tile)])
    return mx.stop_gradient(gaussian_ids[indices]),mx.stop_gradient(offsets)


def render(params,camera):
    if not (0<camera.H<=1024 and 0<camera.W<=1024):
        raise ValueError("Experimental image dimensions exceed bounds")
    n=params["means"].shape[0]
    shapes=((n,3),(n,3),(n,4),(n,1),(n,1,3))
    if set(params)!=set(FIELDS) or any(params[k].shape!=s or params[k].dtype!=mx.float32
                                      for k,s in zip(FIELDS,shapes)):
        raise ValueError("Expected five float32 SH-DC training fields")
    bg=mx.zeros((3,),dtype=mx.float32)
    if n==0:
        return mx.broadcast_to(bg,(camera.H,camera.W,3))+sum(mx.sum(p) for p in params.values())*0
    means,cov,radii,visible,z,colors=project(params,camera)
    ids,offsets=tile_plan(means,radii,visible,z,camera.H,camera.W)
    return composite(means,inverse(cov),mx.sigmoid(params["opacities"]),colors,
                     ids,offsets,bg,camera.H,camera.W,TILE_SIZE)
