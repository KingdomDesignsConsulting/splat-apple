"""Independent float64 training compositor and central-difference oracle."""
import numpy as np


def render(values, ids, offsets, height, width, tile):
    means,conic,opacity,colors,bg = values
    image = np.empty((height,width,3),dtype=np.float64)
    for y,x in np.ndindex(height,width):
        t = (y//tile)*((width+tile-1)//tile)+x//tile
        transmittance = 1.
        pixel = np.zeros(3)
        for index in ids[offsets[t]:offsets[t+1]]:
            d = np.array([x,y])-means[index]
            power = float(-.5*d@conic[index]@d)
            if power > 0:
                continue
            alpha = -np.expm1(-np.exp(power)*float(opacity[index,0]))
            if alpha < 1/255:
                continue
            next_t = transmittance*(1-alpha)
            if next_t < .0001:
                break
            pixel += transmittance*alpha*colors[index]
            transmittance = next_t
        image[y,x] = pixel+transmittance*bg
    return image


def difference(fn, values, step=2e-5):
    working = [np.array(x,dtype=np.float64,copy=True) for x in values]
    result = []
    for array in working:
        grad = np.empty_like(array)
        for index in np.ndindex(array.shape):
            previous = array[index]
            array[index] = previous+step
            hi = fn(working)
            array[index] = previous-step
            lo = fn(working)
            array[index] = previous
            grad[index] = (hi-lo)/(2*step)
        result.append(grad)
    return result


def compare(actual, expected, atol, rtol):
    actual, expected = np.asarray(actual),np.asarray(expected)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Invalid gradient shape or nonfinite value")
    error = np.abs(actual-expected)
    scale = atol+rtol*np.abs(expected)
    return dict(max_abs=float(np.max(error,initial=0)),
                max_scaled=float(np.max(error/scale,initial=0)),
                passed=bool(np.all(error<=scale)))


def project(values, pose, intrinsics):
    """Independent smooth projection for a fixed visibility and tile plan."""
    means,scales,quaternion,opacities,sh = values
    fx,fy,cx,cy = intrinsics
    camera = means@pose[:3,:3].T+pose[:3,3]
    xy, covariances = [], []
    for (x,y,z),s,q in zip(camera,scales,quaternion):
        z = z if z>.01 else 1.
        scalar,*vector = q/np.sqrt(q@q+1e-12)
        u = np.array(vector)
        skew = np.cross(u,np.eye(3)).T
        rotation = (1-2*(u@u))*np.eye(3)+2*np.outer(u,u)+2*scalar*skew
        factor = rotation*np.exp(s)
        jac = np.array([[fx/z,0,-fx*x/z**2],[0,fy/z,-fy*y/z**2]])@pose[:3,:3]
        projected = jac@factor
        cov = projected@projected.T+np.eye(2)*.3
        xy.append([fx*x/z+cx,fy*y/z+cy])
        covariances.append(np.linalg.inv(cov))
    return (np.asarray(xy),np.asarray(covariances),1/(1+np.exp(-opacities)),
            np.clip(sh[:,0,:]*.28209479177387814+.5,0,1))
