"""Independent fixed-plan NumPy oracle and a guarded integration contract."""

from types import SimpleNamespace

import numpy as np

from mlx_gs.training import gradient_reference

FIELDS = ("means", "scales", "quaternions", "opacities", "sh_coeffs")
TILE = 16
ATOL = 2e-5
RTOL = 2e-3


def fixtures():
    # Use noncoincident depths so the reference does not rely on sort tie behavior.
    rng = np.random.default_rng(321)
    camera = SimpleNamespace(W=23, H=19, fx=24., fy=26., cx=9.6, cy=7.4, W2C=np.eye(4))
    overlap = (
        np.array([[-.18, .04, 1.], [.18, -.08, 1.3], [.31, .21, 1.5],
                  [.42, .38, 1.9], [-.17, .03, -.7]]),
        np.log(np.array([[.12, .08, .07], [.15, .1, .2], [.1, .21, .16],
                         [.08, .07, .11], [.2, .13, .2]])),
        np.array([[.7, -.5, .7, .3], [1.3, .1, -.2, .15], [0., 0., 0., 0.],
                  [-.3, .6, .55, .9], [.5, -.7, .8, .9]]),
        np.array([[.9], [.2], [-.1], [-2.], [1.]]),
        rng.uniform(-1.2, 1.2, (5, 1, 3)),
    )
    angle_x, angle_y = .14, -.09
    sx, cx = np.sin(angle_x), np.cos(angle_x)
    sy, cy = np.sin(angle_y), np.cos(angle_y)
    pose = np.eye(4)
    pose[:3, :3] = np.array([[cy, sy*sx, sy*cx], [0, cx, -sx], [-sy, cy*sx, cy*cx]])
    pose[:3, 3] = [.08, -.07, .19]
    rotated = ((overlap[0] - pose[:3, 3]) @ pose[:3, :3], *overlap[1:])
    rotated_camera = SimpleNamespace(**{**vars(camera), "W2C": pose})

    count = 19
    depth = np.linspace(.72, 1.55, count)
    termination = (
        np.column_stack((.017 * depth, -.013 * depth, depth)),
        np.log(np.broadcast_to([.47, .38, .35], (count, 3))),
        np.broadcast_to([1.2, .14, -.35, .1], (count, 4)),
        np.full((count, 1), 5.),
        rng.uniform(-1.5, 1.5, (count, 1, 3)),
    )
    invisible = tuple(v[-1:] for v in overlap)
    empty = tuple(v[:0] for v in overlap)
    for name, values, pose_camera in (("overlap_partial_tiles", overlap, camera),
                                      ("rotated_camera", rotated, rotated_camera),
                                      ("early_termination", termination, camera),
                                      ("no_visible_gaussians", invisible, camera),
                                      ("empty_population", empty, camera)):
        upstream = rng.uniform(-0.17, 0.19, (camera.H, camera.W, 3)).astype(np.float32)
        yield name, tuple(np.array(v, dtype=np.float32, copy=True) for v in values), pose_camera, upstream


def tile_plan(values, projected, camera):
    matrices = projected[1]
    depth = (values[0] @ camera.W2C[:3, :3].T + camera.W2C[:3, 3])[:, 2]
    tile_rows = (camera.H + TILE - 1) // TILE
    tile_columns = (camera.W + TILE - 1) // TILE
    lists = [[] for _ in range(tile_rows * tile_columns)]
    for row in np.argsort(depth, kind="stable"):
        if depth[row] <= .01:
            continue
        covariance = np.linalg.inv(matrices[row])
        radius = min(1000, int(np.ceil(3 * np.sqrt(np.linalg.eigvalsh(covariance)[-1]))))
        bounds = np.floor((projected[0][row] + np.array([[-radius], [radius]])) / TILE).astype(int)
        low, high = np.clip(bounds, 0, (tile_columns - 1, tile_rows - 1))
        for tile_y in range(low[1], high[1] + 1):
            for tile_x in range(low[0], high[0] + 1):
                lists[tile_y * tile_columns + tile_x].append(row)
    ids = np.array([row for rows in lists for row in rows], dtype=np.int64)
    offsets = np.cumsum([0, *(len(rows) for rows in lists)])
    return ids, offsets


def project(values, camera):
    if not len(values[0]):
        return tuple(np.empty((0, *shape)) for shape in ((2,), (2, 2), (1,), (3,)))
    intrinsics = camera.fx, camera.fy, camera.cx, camera.cy
    return gradient_reference.project(values, camera.W2C, intrinsics)


def pixel_reference(projected, ids, offsets, camera, upstream):
    """Differentiate active pixels on a frozen list with ordinary float64 sums."""
    means, conics, opacity, colors = projected
    accum = tuple(np.zeros_like(x) for x in projected)
    gmean, gconic, gopacity, gcolor = accum
    rgb = np.zeros(upstream.shape)
    count = dict(active=0, cutoff=0, terminated=0, positive_power_rejected=0)
    for y, x in np.ndindex(upstream.shape[:2]):
        tile_id = (y // TILE) * ((camera.W + TILE - 1) // TILE) + x // TILE
        eligible = []
        transmittance = 1.
        for row in ids[offsets[tile_id]:offsets[tile_id + 1]]:
            delta = np.array([x, y]) - means[row]
            power = float(-.5 * delta @ conics[row] @ delta)
            if power > 0:
                count["positive_power_rejected"] += 1
                continue
            density = np.exp(power)
            alpha = -np.expm1(-density * opacity[row, 0])
            if alpha < 1. / 255.:
                count["cutoff"] += 1
                continue
            following = transmittance * (1. - alpha)
            if following < 1e-4:
                count["terminated"] += 1
                break
            eligible.append((row, delta, transmittance, density, alpha))
            rgb[y, x] += transmittance * alpha * colors[row]
            transmittance = following
            count["active"] += 1
        suffix = np.zeros(3)
        cotangent = upstream[y, x]
        for row, delta, prefix, density, alpha in reversed(eligible):
            da = prefix * (cotangent @ (colors[row] - suffix))
            dopacity = da * (1. - alpha) * density
            dpower = dopacity * opacity[row, 0]
            gmean[row] += dpower * ((conics[row] + conics[row].T) @ delta) / 2
            gconic[row] -= .5 * dpower * np.outer(delta, delta)
            gopacity[row, 0] += dopacity
            gcolor[row] += cotangent * prefix * alpha
            suffix = (1. - alpha) * suffix + alpha * colors[row]
    return rgb, accum, count


def pullback(values, camera, cotangents):
    """Numerically differentiate only projection, checking the independent VJP."""
    def objective(tensors):
        computed = project(tensors, camera)
        return sum(np.sum(p * g) for p, g in zip(computed, cotangents))

    def quaternion_steps(x):
        # Quaternion normalization uses sqrt(q² + 1e-12), giving a 1e-6 scale
        # for perturbations near zero. At exactly zero its first derivative is zero.
        return min(2e-5, max(1e-10, 1e-5 * np.linalg.norm(x)))

    work = [v.astype(np.float64) for v in values]
    result = []
    for field, array in zip(FIELDS, work):
        gradient = np.zeros_like(array)
        for idx in np.ndindex(array.shape):
            step = quaternion_steps(array[idx[0]]) if field == "quaternions" else 2e-5
            value = array[idx]
            array[idx] = value + step
            high = objective(work)
            array[idx] = value - step
            low = objective(work)
            array[idx] = value
            gradient[idx] = (high - low) / (2 * step)
        result.append(gradient)
    return tuple(result)


def oracle(values, camera, upstream):
    values64 = tuple(v.astype(np.float64) for v in values)
    projected = project(values64, camera)
    ids, offsets = tile_plan(values64, projected, camera)
    image, cotangents, count = pixel_reference(projected, ids, offsets, camera, upstream.astype(np.float64))
    return image, pullback(values64, camera, cotangents), count, ids, offsets


def bitwise_equal(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def contract(mx, np_module, candidate):
    """Call only inside an authorized leased M4 worker."""
    from mlx_gs.training.bounded_tiles import render as frozen_render

    if np_module is not np:
        raise ValueError("Expected NumPy")

    cases = []
    for name, values, camera, upstream in fixtures():
        reference, derivatives, coverage, ids, offsets = oracle(values, camera, upstream)
        inputs = {field: mx.array(value) for field, value in zip(FIELDS, values)}
        metal_camera = SimpleNamespace(**{**vars(camera), "W2C": mx.array(camera.W2C, mx.float32)})
        frozen = np.asarray(frozen_render(inputs, metal_camera))
        cotangent = mx.array(upstream)
        outputs = []
        for _ in range(4):
            def render(*tensors):
                return candidate(dict(zip(FIELDS, tensors)), metal_camera)
            (image,), grads = mx.vjp(render, list(inputs.values()), [cotangent])
            mx.eval(image, *grads)
            outputs.append((np.asarray(image), tuple(np.asarray(x) for x in grads)))
        image, grads = outputs[0]
        compare = {field: gradient_reference.compare(actual, expected, ATOL, RTOL)
                   for field, actual, expected in zip(FIELDS, grads, derivatives)}
        repeatability = {field: all(bitwise_equal(ref, row[1][index]) for row in outputs[1:])
                         for index, (field, ref) in enumerate(zip(FIELDS, grads))}
        forward_equal = bool(bitwise_equal(image, frozen) and
                             all(bitwise_equal(row[0], frozen) for row in outputs[1:]))
        forward_reference = gradient_reference.compare(image, reference, 2e-5, 3e-5)
        interacting = np.unique(ids)
        untouched = np.setdiff1d(np.arange(len(values[0])), interacting)
        unused_gradients_zero = all(not np.any(g[untouched]) for g in grads)
        case_pass = (forward_equal and forward_reference["passed"] and unused_gradients_zero
                     and all(d["passed"] for d in compare.values())
                     and all(repeatability.values()))
        cases.append(dict(name=name, coverage=coverage, interactions=len(ids),
                          empty_tiles=int(np.sum(np.diff(offsets) == 0)),
                          compares=compare, gradient_repeatability=repeatability,
                          candidate_rgb_equals_frozen=forward_equal,
                          forward_reference=forward_reference,
                          unused_gradients_zero=unused_gradients_zero, contract_pass=case_pass))
    return dict(contract_pass=all(x["contract_pass"] for x in cases), cases=cases)


def self_test():
    for name, values, camera, cotangent in fixtures():
        image, grads, count, ids, offsets = oracle(values, camera, cotangent)
        if name == "overlap_partial_tiles":
            assert count["active"] and count["cutoff"] and 0 < len(ids)
            assert all(not d[-1].any() for d in grads)
            assert not grads[2][2].any(), grads[2][2]
        if name == "early_termination":
            assert count["terminated"] > 20, count
        if name in ("no_visible_gaussians", "empty_population"):
            assert not image.any() and all(not x.any() for x in grads)
        values64 = tuple(x.astype(float) for x in values)

        baseline = gradient_reference.render(
            (*project(values64, camera), np.zeros(3)), ids, offsets, camera.H, camera.W, TILE)
        np.testing.assert_allclose(image, baseline, rtol=0, atol=2e-15)
        # Check independent central differences of the full composited objective.
        for field, tensor in enumerate(values64):
            for row in (0, len(tensor) - 1) if len(tensor) > 1 else range(len(tensor)):
                index = (row, *(0 for _ in tensor.shape[1:]))
                hi = [x.copy() for x in values64]
                lo = [x.copy() for x in values64]
                hi[field][index] += 2e-6
                lo[field][index] -= 2e-6
                expected = grads[field][index]
                plus = gradient_reference.render((*project(hi, camera), np.zeros(3)), ids, offsets,
                                                 camera.H, camera.W, TILE)
                minus = gradient_reference.render((*project(lo, camera), np.zeros(3)), ids, offsets,
                                                  camera.H, camera.W, TILE)
                observed = float(np.sum((plus - minus) * cotangent)) / 4e-6
                np.testing.assert_allclose(observed, expected, atol=2e-8, rtol=3e-5)
        print(name, count)


if __name__ == "__main__":
    self_test()
