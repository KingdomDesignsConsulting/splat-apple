"""Experiment with reusing the frozen SSIM weights for one admitted stream."""


def make_loss():
    """Build a loss callable on the active stream with materialized, immutable weights."""
    import mlx.core as mx

    from mlx_gs.training.losses import gaussian_kernel

    window = gaussian_kernel(11, 1.5)
    horizontal = mx.tile(window[None, None, :, None], (3, 1, 1, 1))
    vertical = mx.tile(window[None, :, None, None], (3, 1, 1, 1))
    mx.eval(horizontal, vertical)

    def ssim(image, target):
        if image.ndim != 3 or image.shape != target.shape or image.shape[-1] != 3:
            raise ValueError("Experimental SSIM expects matching HWC RGB images")
        values = mx.stack([image, target, mx.square(image), mx.square(target), image * target])
        values = mx.conv2d(values, horizontal, padding=(0, 5), groups=3)
        mean, target_mean, second, target_second, cross = mx.conv2d(values, vertical, padding=(5, 0), groups=3)
        m1, m2, product = mx.square(mean), mx.square(target_mean), mean * target_mean
        numerator = (2 * product + .01**2) * (2 * (cross - product) + .03**2)
        denominator = (m1 + m2 + .01**2) * (second - m1 + target_second - m2 + .03**2)
        return mx.mean(numerator / denominator)

    def loss_for(image, target):
        return .8 * mx.mean(mx.abs(image - target)) + .2 * (1 - ssim(image, target))

    # Tensor payload size, excluding allocator bookkeeping and cache overhead.
    loss_for.persistent_weight_bytes = horizontal.nbytes + vertical.nbytes
    return loss_for
