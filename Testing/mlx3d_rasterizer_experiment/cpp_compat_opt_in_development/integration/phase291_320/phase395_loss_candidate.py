"""Experimental direct RGB pullback for constant-target five-moment SSIM."""


def make_loss():
    """Keep the Phase 387 forward and both adjoint filters, without the VJP repack."""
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
    def moments(image, target):
        values = mx.stack([image, target, mx.square(image), mx.square(target), image * target])
        return filter_moments(values)

    @moments.vjp
    def moments_vjp(primals, cotangent, _output):
        image, target = primals
        rgb = cotangent[::2]
        # As in Phase 387, the filters are linear and need only the primal layout.
        _, (rgb_cotangent,) = mx.vjp(filter_moments, [rgb], [rgb])
        first, second, cross = rgb_cotangent
        # Stack expands each lane before concatenation. On the reverse tape,
        # MLX visits product, square, then the direct lane's squeeze. Keep that
        # association and Square's inner multiply by two without adding fusion.
        image_cotangent = (target * cross + image * (2 * second)) + first
        return image_cotangent, mx.zeros_like(target)

    def ssim(image, target):
        if image.ndim != 3 or image.shape != target.shape or image.shape[-1] != 3:
            raise ValueError("Experimental SSIM expects matching HWC RGB images")
        mean, target_mean, second, target_second, cross = moments(image, target)
        m1, m2, product = mx.square(mean), mx.square(target_mean), mean * target_mean
        numerator = (2 * product + .01**2) * (2 * (cross - product) + .03**2)
        denominator = (m1 + m2 + .01**2) * (second - m1 + target_second - m2 + .03**2)
        return mx.mean(numerator / denominator)

    def loss_for(image, target):
        target = mx.stop_gradient(target)
        return .8 * mx.mean(mx.abs(image - target)) + .2 * (1 - ssim(image, target))

    loss_for.persistent_weight_bytes = horizontal.nbytes + vertical.nbytes
    return loss_for
