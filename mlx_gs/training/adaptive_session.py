"""Opt-in fixed-population training with a bounded renderer and separable DSSIM."""

import mlx.core as mx

from mlx_gs.training.bounded_tiles import render
from mlx_gs.training.differentiable import FIELDS
from mlx_gs.training.separable_loss import loss_for
from mlx_gs.training.training_session import Session


class AdaptiveSession(Session):
    """Use Phase 200's Adam schedule and version-one checkpoint format."""

    def save(self, path):
        if not 0 < self.params["means"].shape[0] <= 8192:
            raise ValueError("Version-one checkpoints support 1–8192 Gaussians")
        super().save(path)

    def step(self, target, camera):
        snapshots = {
            name: {key: dict(value) if isinstance(value, dict) else value
                   for key, value in optimizer.state.items()}
            for name, optimizer in self.optimizers.items()
        }

        def objective(params):
            image = render(params, camera)
            return loss_for(image, target), image

        try:
            (loss, image), gradients = mx.value_and_grad(objective)(self.params)
            updated = {
                name: self.optimizers[name].apply_gradients(
                    {name: gradients[name]}, {name: self.params[name]}
                )[name] for name in FIELDS
            }
            states = [optimizer.state for optimizer in self.optimizers.values()]
            arrays = [loss, image, *updated.values(), *gradients.values()]
            arrays.extend(optimizer.state[name][moment]
                          for name, optimizer in self.optimizers.items() for moment in ("m", "v"))
            finite = mx.all(mx.stack([mx.all(mx.isfinite(array)) for array in arrays]))
            mx.eval(updated, loss, image, gradients, states, finite)
            if not finite.item():
                raise FloatingPointError("Nonfinite training state")
        except BaseException:
            for name, state in snapshots.items():
                self.optimizers[name].state = state
            raise
        self.params = updated
        self.steps += 1
        return loss, image, gradients
