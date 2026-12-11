"""Experiment with a three-lane backward for constant-target five-moment SSIM."""


def make_loss():
    """Build a first-order RGB loss for immutable prepared targets on the active stream."""
    import mlx.core as mx

    from mlx_gs.training.losses import gaussian_kernel

    window = gaussian_kernel(11, 1.5)
    horizontal = mx.tile(window[None, None, :, None], (3, 1, 1, 1))
    vertical = mx.tile(window[None, :, None, None], (3, 1, 1, 1))
    mx.eval(horizontal, vertical)

    def filter_moments(values):
        first = mx.conv2d(values, horizontal, padding=(0, 5), groups=3)
        return mx.conv2d(first, vertical, padding=(5, 0), groups=3)

    @mx.custom_function
    def moments(values):
        return filter_moments(values)

    @moments.vjp
    def moments_vjp(_primals, cotangent, _output):
        # Convolutions do not mix batch lanes. The target and target square
        # cannot contribute to the RGB pullback when the target is constant.
        rgb = cotangent[::2]
        # Both filters preserve shape and are linear, so the input derivative
        # needs only the primal shape and dtype. Avoid gathering primal values.
        _, (rgb_cotangent,) = mx.vjp(filter_moments, [rgb], [rgb])
        first, second, cross = rgb_cotangent
        zero = mx.zeros_like(first)
        # Keep the original pack outside the custom operation. Its ordinary
        # pullback receives the same lane order and accumulates the three terms.
        return mx.stack([first, zero, second, zero, cross])

    def ssim(image, target):
        if image.ndim != 3 or image.shape != target.shape or image.shape[-1] != 3:
            raise ValueError("Experimental SSIM expects matching HWC RGB images")
        values = mx.stack([image, target, mx.square(image), mx.square(target), image * target])
        mean, target_mean, second, target_second, cross = moments(values)
        m1, m2, product = mx.square(mean), mx.square(target_mean), mean * target_mean
        numerator = (2 * product + .01**2) * (2 * (cross - product) + .03**2)
        denominator = (m1 + m2 + .01**2) * (second - m1 + target_second - m2 + .03**2)
        return mx.mean(numerator / denominator)

    def loss_for(image, target):
        target = mx.stop_gradient(target)
        return .8 * mx.mean(mx.abs(image - target)) + .2 * (1 - ssim(image, target))

    loss_for.persistent_weight_bytes = horizontal.nbytes + vertical.nbytes
    return loss_for
