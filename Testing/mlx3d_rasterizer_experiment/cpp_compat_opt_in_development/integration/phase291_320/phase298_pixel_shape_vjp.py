"""CPU diagnostic for shape derivatives on frozen tile, alpha and termination branches.

Evaluate one Gaussian only. Fixed pixel order and NumPy float64 are deliberate.
This is a smooth geometry reference, independent of the native atomic conic reduction.
"""
import numpy as np


def projected_axes(mean, scales, quaternion, pose, focal):
    """Map scaled principal axes to the image and differentiate w.r.t. raw quaternion."""
    center = pose[:3, :3] @ mean + pose[:3, 3]
    x, y, z = center
    if z <= .01:
        raise ValueError("The diagnostic requires a visible Gaussian")
    fx, fy = focal
    jac = np.array([[fx / z, 0, -fx*x/z**2], [0, fy/z, -fy*y/z**2]]) @ pose[:3, :3]
    norm = np.sqrt(quaternion @ quaternion + 1e-12)
    q = quaternion / norm
    w, u = q[0], q[1:]
    identity = np.eye(3)
    skew = np.cross(u, identity).T
    rot = (1 - 2*(u@u))*identity + 2*np.outer(u,u) + 2*w*skew
    lengths = np.exp(scales)
    axes = (jac @ rot) * lengths
    directions = []
    normalization = (np.eye(4)-np.outer(q,q))/norm
    for tangent in normalization.T:
        dw, du = tangent[0], tangent[1:]
        dr = (-4*(u@du)*identity + 2*(np.outer(u,du)+np.outer(du,u))
              + 2*dw*skew + 2*w*np.cross(du,identity).T)
        directions.append((jac @ dr) * lengths)
    return axes, np.stack(directions)


def shape_vjp(centered_pixels, power_vjp, axes, quaternion_axes_vjp, dtype=np.float64):
    """Direct contraction before reduction; no aggregated conic matrix is formed."""
    # Diagonalize A A^T + 0.3I without subtracting nearly equal determinants.
    basis, singular, vt = np.linalg.svd(np.asarray(axes, dtype=dtype), full_matrices=False)
    coordinates = (np.asarray(centered_pixels, dtype=dtype) @ basis) / (singular*singular + .3)
    projected = (coordinates * singular) @ vt
    weighted = np.asarray(power_vjp, dtype=dtype)[:, None] * projected
    scales = np.sum(weighted * projected, axis=0, dtype=dtype)
    quaternion = np.array([np.sum(weighted * (coordinates @ (basis.T @ derivative)),dtype=dtype)
                           for derivative in np.asarray(quaternion_axes_vjp,dtype=dtype)])
    return np.concatenate([scales,quaternion])


def pixel_weights(data, row):
    """Reconstruct continuous pixel weights from captured inputs on the touched tiles.

    Uses CPU float64 support decisions. The measured RGB disagreement bounds how
    closely this reconstructed branch trace agrees with the original captured image.
    """
    h,w = data["rgb"].shape[:2]
    tile = int(data["tile_size"])
    columns = (w+tile-1)//tile
    ids, offsets = data["ids"],data["offsets"]
    counts = np.r_[0,np.cumsum(ids==row)]
    tiles = np.flatnonzero(np.diff(counts[offsets]))
    pixels, weights = [], []
    error = 0.
    for t in tiles:
        rows=ids[offsets[t]:offsets[t+1]]
        pos, = np.flatnonzero(rows==row)
        y,x=divmod(int(t),columns)
        yy,xx=np.mgrid[y*tile:min(h,(y+1)*tile), x*tile:min(w,(x+1)*tile)]
        diff=np.stack((xx,yy),axis=-1).reshape(-1,1,2)-data["means"][rows].astype(float)
        power=-.5*np.einsum("pgi,gij,pgj->pg",diff,data["conics"][rows].astype(float),diff)
        optical=np.exp(np.minimum(power,0))*data["opacity"][rows].reshape(-1)
        alpha=-np.expm1(-optical)
        alpha[(power>0)|(alpha<1/255)]=0
        alpha[np.cumprod(1-alpha,axis=1)<1e-4]=0
        trans=np.c_[np.ones(len(diff)),np.cumprod(1-alpha,axis=1)]
        colors=data["colors"][rows].astype(float)
        rgb=(trans[:,:-1]*alpha)@colors
        error=max(error,float(np.max(abs(rgb-data["rgb"][yy,xx].reshape(-1,3)))))
        suffix=np.zeros_like(rgb)
        for j in range(len(rows)-1,pos,-1):
            suffix+=alpha[:,j,None]*(colors[j]-suffix)
        da=trans[:,pos]*np.sum(data["cotangent"][yy,xx].reshape(-1,3)*(colors[pos]-suffix),axis=1)
        active=alpha[:,pos]>0
        weights.append((da*(1-alpha[:,pos])*optical[:,pos])[active])
        pixels.append(diff[active,pos])
    if not tiles.size or not sum(len(p) for p in pixels):
        raise ValueError("No active pixels for the selected Gaussian")
    return np.concatenate(pixels),np.concatenate(weights),error
