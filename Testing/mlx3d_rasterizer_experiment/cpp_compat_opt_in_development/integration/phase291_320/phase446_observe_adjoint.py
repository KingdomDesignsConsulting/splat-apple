"""Observe Phase 409 forward in both arms and the selected Phase 423 adjoint."""

from contextlib import contextmanager
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phase140_gpu_lease import require_inherited_lease
from phase291_320 import phase412_observe_filter as kitchen, phase413_observe_room_filter as room
from phase291_320 import phase423_filter_adjoint as adjoint
from run_phase297_replay import check

original = kitchen.observed_route


@contextmanager
def observed(route, start, end, size):
    require_inherited_lease()
    from mlx_gs.training.deterministic_shape_directional import DirectionalShapeSession

    check(route in ("adjoint", "fixed"), "Unexpected filter arm")
    candidate = route == "adjoint"
    kernel = adjoint.kernel
    axes = []
    step = DirectionalShapeSession.step
    loss = partial(adjoint.make_loss, "descending") if candidate else kitchen.fixed.make_loss

    def observed_kernel(extent, axis, order):
        check(extent == (3, size[1], size[0], 3) and order == "descending", "Unexpected adjoint")
        dispatch = kernel(extent, axis, order)

        def invoke(**kwargs):
            result = dispatch(**kwargs)
            axes.append(axis)
            return result

        return invoke

    def observed_step(session, target, camera):
        result = step(session, target, camera)
        count = session.steps - start
        check(len(axes) == (2 * count if candidate else 0) and
              (not candidate or axes[-2:] == ["vertical", "horizontal"]), "Adjoint dispatch differs")
        return result

    with (patch.object(kitchen.fixed, "make_loss", loss), patch.object(adjoint, "kernel", observed_kernel),
          patch.object(DirectionalShapeSession, "step", observed_step),
          original("fixed", start, end, size) as proof):
        yield dict(proof, route=route, adjoint_axes=axes, adjoint_proof=adjoint.cpu_preflight())


def main():
    require_inherited_lease()
    if sys.argv[1] == "room":
        @contextmanager
        def room_route(route, *args):
            check(route == "fixed", "Unexpected Room observer")
            with observed("adjoint", *args) as trace:
                yield trace

        with (patch.object(room, "observed_route", room_route),
              patch.object(sys, "argv", [sys.argv[0], *sys.argv[2:]])):
            room.main()
    else:
        with patch.object(kitchen, "observed_route", observed):
            kitchen.main()


if __name__ == "__main__":
    main()
