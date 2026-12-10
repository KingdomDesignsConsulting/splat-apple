"""Independent FP64 ordered compositor cotangents and world-mean derivatives."""
import numpy as np

from mlx_gs.training import gradient_reference


FIELDS = ("means", "scales", "quaternions", "opacities", "sh_coeffs")
PROJECTED = ("means", "conics", "opacities", "colors")


def witness_tiles(ids, offsets, row):
    slots = np.flatnonzero(ids == row)
    tiles = np.searchsorted(offsets[1:], slots, side="right")
    if not len(tiles) or len(np.unique(tiles)) != len(tiles):
        raise ValueError("Expected one witness interaction per frozen tile")
    return tiles


def tile_pixels(tile, width, height):
    columns = (width + 15) // 16
    left, top = 16*(tile % columns), 16*(tile // columns)
    return np.mgrid[top:min(top+16, height), left:min(left+16, width)]


def signed_cotangent(ids, offsets, row, width, height, seed):
    result = np.zeros((height, width, 3), dtype=np.float32)
    rng = np.random.default_rng(seed)
    for tile in witness_tiles(ids, offsets, row):
        yy, xx = tile_pixels(tile, width, height)
        result[yy, xx] = rng.uniform(-.125, .125, (*yy.shape, 3)).astype(np.float32)
    return result


def projected_reference(projected, ids, offsets, row, cotangent):
    """Keep identical ordered memberships while evaluating each input's FP64 branches."""
    height, width, channels = cotangent.shape
    if channels != 3:
        raise ValueError("Expected H×W×3 upstream values")
    totals = [np.zeros(shape) for shape in ((2,), (2, 2), (1,), (3,))]
    active_rows, active_layers = [], []
    cutoff = 1/255
    for tile in witness_tiles(ids, offsets, row):
        members = ids[offsets[tile]:offsets[tile+1]]
        position, = np.flatnonzero(members == row)
        centers, conics, opacity, colors = [np.asarray(part[members], dtype=np.float64) for part in projected]
        yy, xx = tile_pixels(tile, width, height)
        pixels = np.column_stack((xx.ravel(), yy.ravel()))
        upstream = cotangent[yy, xx].reshape(-1, 3).astype(np.float64)
        deltas = pixels[None, :, :] - centers[:, None, :]
        power = -.5*np.einsum("rpi,rij,rpj->rp", deltas, conics, deltas, optimize=True)
        exponent = np.exp(np.minimum(power, 0))
        alpha = np.where(power > 0, 0, -np.expm1(-exponent * opacity))
        alpha = np.where(alpha >= cutoff, alpha, 0)
        following = np.cumprod(1-alpha, axis=0)
        active = (alpha > 0) & (following >= 1e-4)
        effective = np.where(active, alpha, 0)
        prefix = np.vstack((np.ones((1, len(pixels))), following[:-1]))[position]
        suffix = np.zeros_like(upstream)
        for later in range(len(members)-1, position, -1):
            suffix = effective[later, :, None]*colors[later] + (1-effective[later, :, None])*suffix
        visible = active[position]
        d_alpha = prefix * np.einsum("pi,pi->p", upstream, colors[position]-suffix)
        d_opacity = np.where(visible, d_alpha*(1-alpha[position])*exponent[position], 0)
        d_power = d_opacity * opacity[position, 0]
        symmetric = (conics[position]+conics[position].T)*.5
        delta = deltas[position]
        terms = (np.einsum("p,ij,pj->i", d_power, symmetric, delta),
                 -.5*np.einsum("p,pi,pj->ij", d_power, delta, delta),
                 np.array([d_opacity.sum()]),
                 np.einsum("p,pi->i", prefix*effective[position], upstream))
        for total, value in zip(totals, terms, strict=True):
            total += value
        active_rows.append(visible)
        active_layers.append(active)
    return tuple(totals), np.concatenate(active_rows), np.concatenate([mask.ravel() for mask in active_layers])


def mean_reference(values, row, pose, intrinsics, cotangent):
    """Refine a centered independent smooth FP64 world-position derivative."""
    local = [np.array(value[row:row+1], dtype=np.float64, copy=True) for value in values]
    pose, intrinsics = np.asarray(pose, dtype=np.float64), np.asarray(intrinsics, dtype=np.float64)

    def objective(mean):
        projected = gradient_reference.project([mean, *local[1:]], pose, intrinsics)
        return sum(float(np.sum(lhs[0]*rhs)) for lhs, rhs in zip(projected, cotangent, strict=True))

    coarse = gradient_reference.difference(lambda p: objective(p[0]), [local[0]], step=1e-6)[0][0]
    fine = gradient_reference.difference(lambda p: objective(p[0]), [local[0]], step=5e-7)[0][0]
    return fine, gradient_reference.compare(coarse, fine, 2e-7, 2e-4)
