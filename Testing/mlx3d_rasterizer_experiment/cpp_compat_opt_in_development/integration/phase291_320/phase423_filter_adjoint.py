"""Three-lane separable input adjoint. Preserve the Phase 409 forward exactly."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from phase291_320 import phase409_fixed_filter as forward

require = forward.require
FORWARD_SHA = "6999fc300439945289de02bcf27962a213e30ee6340f39a62c0e02bb1a8cbdf4"
SEED = 423
SHAPES = tuple((3, *shape[1:]) for shape in forward.SHAPES)
CASES = ("ordinary", "signed", "sparse", "edge")
AXES = forward.AXES
ORDERS = ("ascending", "descending")
SOURCE = """
    const int i = int(thread_position_in_grid.x);
    const int channel = i % 3;
    const int position = (i / STRIDE) % LENGTH;
    float acc = 0.0f;
    #pragma unroll
    for (int tap = 0; tap < 11; ++tap) {
        const int offset = OFFSET;
        const float x = (position + offset >= 0 && position + offset < LENGTH)
            ? values[i + offset * STRIDE] : 0.0f;
        acc = metal::fma(x, weights[channel * 11 + (5 - offset)], acc);
    }
    filtered[i] = acc;
"""


def shader(shape, axis, order):
    require(shape in SHAPES and axis in AXES and order in ORDERS, "Unsupported adjoint descriptor")
    _, height, width, _ = shape
    stride, length = (3, width) if axis == AXES[0] else (3 * width, height)
    offset = "tap - 5" if order == ORDERS[0] else "5 - tap"
    return SOURCE.replace("STRIDE", str(stride)).replace("LENGTH", str(length)).replace("OFFSET", offset)


def derived():
    require(sha256(Path(forward.__file__).read_bytes()).hexdigest() == FORWARD_SHA,
            "Phase 409 source changed")
    text = forward.derived()
    before = "_, (rgb_cotangent,) = mx.vjp(filter_moments, [rgb], [rgb])"
    after = "rgb_cotangent = adjoint(mx, rgb, horizontal, vertical, order)"
    require(text.count(before) == 1 and text.count("return fixed(mx, values, horizontal, vertical)") == 1,
            "Expected exactly one compact pullback and one fixed forward")
    return text.replace(before, after)


def cpu_preflight():
    proof = forward.cpu_preflight()
    text = derived()
    compile(text, "<phase423-adjoint>", "exec")
    shaders = {f"{shape[1]}x{shape[2]}-{a}-{o}": sha256(shader(shape, a, o).encode()).hexdigest()
               for shape in SHAPES for a in AXES for o in ORDERS}
    return dict(forward=proof, forward_sha256=FORWARD_SHA, derived_sha256=sha256(text.encode()).hexdigest(),
                shaders=shaders, shapes=list(map(list, SHAPES)), cases=list(CASES), orders=list(ORDERS),
                max_axis_output_bytes=3*480*640*3*4, threadgroup_scratch_bytes=0)


@lru_cache(maxsize=8)
def kernel(shape, axis, order):
    import mlx.core as mx

    return mx.fast.metal_kernel(f"splat_phase423_{axis}_{order}_{shape[1]}x{shape[2]}",
                                ["values", "weights"], ["filtered"], shader(shape, axis, order))


def apply_axis(mx, values, weights, axis, order):
    shape = tuple(values.shape)
    expected = (3, 1, 11, 1) if axis == AXES[0] else (3, 11, 1, 1)
    require(shape in SHAPES and axis in AXES and order in ORDERS and tuple(weights.shape) == expected
            and values.dtype == weights.dtype == mx.float32, "Unexpected adjoint geometry or precision")
    return kernel(shape, axis, order)(inputs=[values, weights], output_shapes=[shape], output_dtypes=[mx.float32],
        grid=(values.size, 1, 1), threadgroup=(256, 1, 1))[0]


def adjoint(mx, rgb, horizontal, vertical, order):
    first = apply_axis(mx, rgb, vertical, AXES[1], order)
    return apply_axis(mx, first, horizontal, AXES[0], order)


def make_loss(order):
    from phase140_gpu_lease import require_inherited_lease

    require_inherited_lease()
    require(order in ORDERS, "An exact global accumulation order is required")
    cpu_preflight()
    scope = {"fixed": forward.fixed, "adjoint": adjoint, "order": order}
    exec(compile(derived(), "<phase423-adjoint>", "exec"), scope)
    return scope["make_loss"]()


def comparison(mx, reference, test, shape):
    import numpy as np

    mx.eval(reference, test)
    a, b = np.asarray(reference), np.asarray(test)
    require(a.shape == b.shape == shape and a.dtype == b.dtype == np.float32 and
            np.isfinite(a).all() and np.isfinite(b).all(), "Unexpected adjoint output")
    count = int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32)))
    return dict(exact=count == 0, unequal_values=count, max_abs=float(np.max(np.abs(a - b))),
                stock_sha256=sha256(a.tobytes()).hexdigest(), test_sha256=sha256(b.tobytes()).hexdigest())


def probe(mx, shape, case, rng, horizontal, vertical):
    import numpy as np

    raw = rng.random(shape, dtype=np.float32)
    if case != "ordinary":
        raw *= 2
        raw -= 1
    if case == "sparse":
        raw[rng.random(shape, dtype=np.float32) >= .01] = 0
    if case == "edge":
        raw[:, 6:-6, 6:-6, :] = 0
        raw[:, 0, 0, :] = [1., -1., -0.]
        raw[:, -1, -1, :] = [-1., 0., 1.]
    values = mx.array(raw)

    def x(t):
        return mx.conv2d(t, horizontal, padding=(0, 5), groups=3)

    def y(t):
        return mx.conv2d(t, vertical, padding=(5, 0), groups=3)

    results = {order: {} for order in ORDERS}
    for name, function in zip((*AXES, "composed"), (x, y, lambda t: y(x(t))), strict=True):
        _, (reference,) = mx.vjp(function, [values], [values])
        for order in ORDERS:
            if name == "composed":
                test = adjoint(mx, values, horizontal, vertical, order)
            else:
                test = apply_axis(mx, values, horizontal if name == AXES[0] else vertical, name, order)
            results[order][name] = comparison(mx, reference, test, shape)
    # Exercise the actual custom operation as well as standalone input adjoints.
    image, target = values[0], values[1]

    def objective(loss):
        return mx.value_and_grad(lambda t: loss(t, target))(image)

    loss, grad = objective(forward.make_loss())
    for order in ORDERS:
        value, cotangent = objective(make_loss(order))
        results[order]["loss"] = comparison(mx, loss, value, ())
        results[order]["image_vjp"] = comparison(mx, grad, cotangent, shape[1:])
    return dict(shape=list(shape), case=case, input_sha256=sha256(raw.tobytes()).hexdigest(), orders=results)


def select(cases):
    require([(c["shape"], c["case"]) for c in cases] == [(list(s), c) for s in SHAPES for c in CASES],
            "Unexpected synthetic case coverage")
    for case in cases:
        require(set(case["orders"]) == set(ORDERS), "Missing accumulation order")
        for tests in case["orders"].values():
            require(set(tests) == {*AXES, "composed", "loss", "image_vjp"} and
                    all(t["exact"] == (t["unequal_values"] == 0) == (t["stock_sha256"] == t["test_sha256"])
                        for t in tests.values()), "Invalid adjoint witness")
    return next((o for o in ORDERS if all(t["exact"] for c in cases for t in c["orders"][o].values())), None)


def witness(mx):
    from phase140_gpu_lease import require_inherited_lease
    from phase412_gpu_admission import host_guard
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
    order = select(rows)
    require(require_inherited_lease() == fd, "Adjoint witness lost the lease")
    return dict(exact_gate=order is not None, selected_order=order, cases=rows, proof=proof,
                window_sha256=sha256(np.asarray(window).tobytes()).hexdigest(), image_reads=0)
