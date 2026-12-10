"""Experimental deterministic SH0 trainer with a directional mean VJP."""

from mlx_gs.training.deterministic_shape_keyfix import _KeyfixAdaptiveSession, render
from mlx_gs.training.directional_identity import require_identity
from mlx_gs.training.practical_session import PracticalSession


class DirectionalShapeSession(PracticalSession, _KeyfixAdaptiveSession):
    """Bind the experimental mean pullback to a distinct prepared run."""

    def __init__(self, params, identity, policy, sampler_order, seed):
        require_identity(identity)
        super().__init__(params, identity, policy, sampler_order, seed)

    @classmethod
    def load(cls, path, identity):
        require_identity(identity)
        return super().load(path, identity)

    def _render(self, params, camera):
        return render(params, camera, directional=True)
