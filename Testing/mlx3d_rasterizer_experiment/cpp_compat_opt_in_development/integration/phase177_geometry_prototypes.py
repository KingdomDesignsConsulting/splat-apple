"""Diagnostic-only exact rejection, approximate LOD, and spatial bounds."""
import hashlib
from time import perf_counter


def near_plane_source(source):
    anchor="    const float z_safe = (z > znear ? z : 1.0f);"
    if source.count(anchor)!=1:
        raise ValueError("Unexpected protected projection layout")
    early="""    if (z <= znear) {
        depths[g] = z;
        counts[g] = 0;
        xy[2*g] = 0; xy[2*g+1] = 0;
        for (uint k=0; k<4; ++k) {
            conic_opac[4*g+k] = 0;
            rgbh[4*g+k] = (half)0;
            bbox[4*g+k] = 0;
        }
        return;
    }
"""
    return source.replace(anchor,early+anchor)


def exact_kernel(mx,module):
    source=near_plane_source(module._CPP_COMPAT_GEOMETRY_SRC)
    function=mx.fast.metal_kernel(name="phase177_near_plane_exact",
        input_names=["means","cov3d","opacities","colors","fparams","iparams"],
        output_names=["xy","depths","conic_opac","rgbh","bbox","counts"],source=source)
    return function,hashlib.sha256(source.encode()).hexdigest()


def lod_indices(np,centers,scale,opacity,pose,keep):
    depth=centers@pose[2,:3]+pose[2,3]
    projected=np.exp(2*np.clip(scale,-30,20))/np.maximum(depth,.01)**2
    score=projected/(1+np.exp(-np.clip(opacity,-60,60)))
    score[depth<=0]=0
    n=max(1,int(len(centers)*keep))
    return np.sort(np.argsort(-score,kind="stable")[:n]).astype(np.int32)


def compare_images(np,actual,expected):
    diff=actual-expected
    error=np.abs(diff)
    mse=float(np.mean(diff.astype(np.float64)**2))
    h,w=actual.shape[:2]
    def tiles(im):
        return im[:h//8*8,:w//8*8].reshape(h//8,8,w//8,8,3).transpose(0,2,4,1,3).reshape(-1,64)
    x=tiles(actual)
    y=tiles(expected)
    xbar,ybar=x.mean(axis=1),y.mean(axis=1)
    covariance=np.mean((x-xbar[:,None])*(y-ybar[:,None]),axis=1)
    ssim=((2*xbar*ybar+.0001)*(2*covariance+.0009)/
          ((xbar*xbar+ybar*ybar+.0001)*(x.var(axis=1)+y.var(axis=1)+.0009)))
    return dict(psnr=None if not mse else float(-10*np.log10(mse)),ssim=float(ssim.mean()),
                mae=float(error.mean()),p99=float(np.quantile(error,.99)),maximum=float(error.max()),
                pixels_over_002=float(np.mean(np.max(error,axis=-1)>.02))),diff


def hierarchy(np,points,leaf_size=512):
    order=np.argsort(points[:,2],kind="stable").astype(np.int32)
    sorted_points=points[order]
    nodes=[]
    def build(left,right):
        x=sorted_points[left:right]
        bounds=(x.min(axis=0),x.max(axis=0))
        children=()
        if right-left>leaf_size:
            mid=(left+right)//2
            children=(build(left,mid),build(mid,right))
        nodes.append((left,right,*bounds,children))
        return len(nodes)-1
    build(0,len(points))
    return order,nodes


def bound_probe(np,points,pose,near):
    start=perf_counter()
    order,nodes=hierarchy(np,points)
    setup=(perf_counter()-start)*1000
    normal=pose[2,:3].astype(np.float64)
    bias=float(pose[2,3])
    start=perf_counter()
    rejected=[]
    pending=[len(nodes)-1]
    visited=0
    while pending:
        left,right,lo,hi,children=nodes[pending.pop()]
        visited+=1
        upper=np.where(normal>=0,hi,lo)@normal+bias
        slack=1e-5*(np.maximum(np.abs(lo),np.abs(hi))@np.abs(normal)+abs(bias)+1)
        if upper+slack<near:
            rejected.append(order[left:right])
        else:
            pending.extend(children)
    elapsed=(perf_counter()-start)*1000
    ids=np.concatenate(rejected) if rejected else np.zeros((0,),dtype=np.int32)
    # Check definite rejection against actual native depth outputs in the worker.
    return dict(build_ms=setup,traversal_ms=elapsed,nodes=len(nodes),visited=visited,
                bytes_lower_bound=int(order.nbytes+len(nodes)*40),rejected=len(ids)),ids
