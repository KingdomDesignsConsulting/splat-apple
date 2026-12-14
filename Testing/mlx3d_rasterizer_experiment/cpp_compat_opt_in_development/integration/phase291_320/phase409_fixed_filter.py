"""Bounded Phase 409 forward-only Gaussian filter experiment, with the Phase 387 VJP."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

COMPACT_SHA = "f5c14dbbb4441d61a94a45f299f93ecb476411643926444dd37fe60bd6af3531"
LOSS_SHA = "120977e58a2edec6da540d0b3e53b912d1f679dbc490d9cc99fbfbc440ea4a4a"
SHAPES = ((5, 480, 640, 3), (5, 256, 384, 3))
CASES = ("ordinary", "signed", "edge")
AXES = ("horizontal", "vertical")
SEED = 409
SOURCE = """
    const int i = int(thread_position_in_grid.x);
    const int channel = i % 3;
    const int p = (i / STRIDE) % LENGTH;
    float acc = 0.0f;
    #pragma unroll
    for (int tap = 0; tap < 11; ++tap) {
        const int offset = tap - 5;
        const float sample_value = (p + offset >= 0 && p + offset < LENGTH)
            ? values[i + offset * STRIDE] : 0.0f;
        acc = metal::fma(sample_value, weights[channel * 11 + tap], acc);
    }
    filtered[i] = acc;
"""


def require(valid, message):
    if not valid:
        raise ValueError(message)


def shader(shape, axis):
    require(shape in SHAPES and axis in AXES, "Unsupported fixed filter extent or axis")
    _, height, width, _ = shape
    stride, length = (3, width) if axis == AXES[0] else (3 * width, height)
    return SOURCE.replace("STRIDE", str(stride)).replace("LENGTH", str(length))


def derived():
    path = Path(__file__).with_name("phase387_loss_candidate.py")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == COMPACT_SHA, "Compact-loss control changed")
    before = "        return filter_moments(values)"
    after = "        return fixed(mx, values, horizontal, vertical)"
    text = raw.decode()
    require(text.count(before) == 1, "Expected only the forward binding")
    return text.replace(before, after)


def cpu_preflight():
    loss = Path(__file__).resolve().parents[5] / "mlx_gs/training/losses.py"
    require(sha256(loss.read_bytes()).hexdigest() == LOSS_SHA, "Gaussian window source differs")
    text = derived()
    compile(text, "<phase409-forward-only>", "exec")
    shaders = {f"{h}x{w}-{axis}": sha256(shader((n, h, w, c), axis).encode()).hexdigest()
               for n, h, w, c in SHAPES for axis in AXES}
    return dict(compact_sha256=COMPACT_SHA, loss_sha256=LOSS_SHA, derived_sha256=sha256(text.encode()).hexdigest(),
                shaders=shaders, seed=SEED, cases=list(CASES), shapes=[list(s) for s in SHAPES],
                max_axis_output_bytes=5 * 480 * 640 * 3 * 4, threadgroup_scratch_bytes=0)


@lru_cache(maxsize=4)
def kernel(shape, axis):
    import mlx.core as mx

    return mx.fast.metal_kernel(f"splat_phase409_{axis}_{shape[1]}x{shape[2]}",
                                ["values", "weights"], ["filtered"], shader(shape, axis))


def apply_axis(mx, values, weights, axis):
    shape = tuple(values.shape)
    expected = (3, 1, 11, 1) if axis == AXES[0] else (3, 11, 1, 1)
    require(shape in SHAPES and axis in AXES and tuple(weights.shape) == expected and
            values.dtype == weights.dtype == mx.float32, "Unexpected fixed filter input")
    return kernel(shape, axis)(inputs=[values, weights], output_shapes=[shape], output_dtypes=[mx.float32],
                               grid=(values.size, 1, 1), threadgroup=(256, 1, 1))[0]


def fixed(mx, values, horizontal, vertical):
    return apply_axis(mx, apply_axis(mx, values, horizontal, AXES[0]), vertical, AXES[1])


def make_loss():
    from phase140_gpu_lease import require_inherited_lease

    require_inherited_lease()
    cpu_preflight()
    scope = {"fixed": fixed}
    exec(compile(derived(), "<phase409-forward-only>", "exec"), scope)
    return scope["make_loss"]()


def separate_rounding(values, weights, axis):
    """Diagnostic only. Force a float32 store between multiply and add."""
    import numpy as np

    dim = 2 if axis == AXES[0] else 1
    pad = [(0, 0)] * 4
    pad[dim] = (5, 5)
    padded = np.pad(values, pad)
    total, product = np.zeros_like(values), np.empty_like(values)
    for tap in range(11):
        selection = [slice(None)] * 4
        selection[dim] = slice(tap, tap + values.shape[dim])
        np.multiply(padded[tuple(selection)], weights.reshape(3, 11)[:, tap], out=product)
        np.add(total, product, out=total)
    return total


def compare(mx, values, weights, axis):
    import numpy as np

    padding = (0, 5) if axis == AXES[0] else (5, 0)
    stock = mx.conv2d(values, weights, padding=padding, groups=3)
    test = apply_axis(mx, values, weights, axis)
    mx.eval(stock, test)
    a, b = np.asarray(stock), np.asarray(test)
    require(a.shape == b.shape == tuple(values.shape) and a.dtype == b.dtype == np.float32 and
            np.isfinite(a).all() and np.isfinite(b).all(), "Invalid filter output")
    count = int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32)))
    result = dict(axis=axis, exact=count == 0, unequal_values=count,
                  stock_sha256=sha256(a.tobytes()).hexdigest(), fixed_sha256=sha256(b.tobytes()).hexdigest())
    if count:
        diagnostic = separate_rounding(np.asarray(values), np.asarray(weights), axis)
        result.update(max_abs=float(np.max(np.abs(a - b))),
                      separate_rounding_matches_stock=diagnostic.tobytes() == a.tobytes())
    return stock, result


def probe(mx, shape, case, rng, horizontal, vertical):
    import numpy as np

    raw = rng.random(shape, dtype=np.float32)
    if case == "signed":
        raw *= 2
        raw -= 1
    elif case == "edge":
        raw[:, 6:-6, 6:-6, :] = 0
        raw[:, 0, 0, :] = [1., -1., -0.]
        raw[:, -1, -1, :] = [-1., 0., 1.]
    values = mx.array(raw)
    first, x = compare(mx, values, horizontal, AXES[0])
    # Isolate vertical arithmetic using identical stock horizontal bytes even on mismatch.
    _, y = compare(mx, first, vertical, AXES[1])
    return dict(shape=list(shape), case=case, input_sha256=sha256(raw.tobytes()).hexdigest(),
                axes=[x, y], exact=x["exact"] and y["exact"])


def witness(mx):
    from phase140_gpu_lease import require_inherited_lease
    from run_phase407_subgroup_profile import host_guard
    from run_phase297_replay import resource
    from mlx_gs.training.losses import gaussian_kernel
    import numpy as np

    fd = require_inherited_lease()
    proof = cpu_preflight()
    rng = np.random.default_rng(SEED)
    window = gaussian_kernel(11, 1.5)
    horizontal = mx.tile(window[None, None, :, None], (3, 1, 1, 1))
    vertical = mx.tile(window[None, :, None, None], (3, 1, 1, 1))
    mx.eval(horizontal, vertical)
    rows = []
    for shape in SHAPES:
        for case in CASES:
            row = probe(mx, shape, case, rng, horizontal, vertical)
            row["resources"] = resource(mx)
            row["host"] = host_guard()
            rows.append(row)
    require(require_inherited_lease() == fd, "Phase 409 witness lost the lease")
    return dict(exact_gate=all(row["exact"] for row in rows), cases=rows, proof=proof,
                window_sha256=sha256(np.asarray(window).tobytes()).hexdigest(), image_reads=0)
