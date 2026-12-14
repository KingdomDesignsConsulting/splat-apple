"""Reuse the sustained observer with subgroup tiles on both loss routes."""

from contextlib import contextmanager, redirect_stdout
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phase140_gpu_lease import require_inherited_lease
from phase291_320 import phase387_loss_candidate as compact, phase401_raster_subgroup_liveness as tiles
from phase291_320 import phase409_fixed_filter as fixed
import qualification_common as common
from run_phase164_dense import memory
from run_phase297_replay import check
from run_phase407_subgroup_profile import host_guard


def sample():
    with redirect_stdout(sys.stderr):
        return host_guard()


@contextmanager
def observed_route(route, start, end, size):
    fd = require_inherited_lease()
    check(route in ("compact", "fixed"), "Unexpected loss route")
    import mlx.core as mx
    from mlx_gs.training.deterministic_shape_directional import DirectionalShapeSession
    from mlx_gs.training import deterministic_shape as shape, deterministic_shape_keyfix as keyfix

    check(keyfix._backward is shape._backward and shape._backward.__globals__ is vars(shape),
          "Subgroup kernel factory cannot be resolved")
    original_step = DirectionalShapeSession.step
    original_tiles = tiles.candidate_kernels
    original_kernel = fixed.kernel
    dispatch = dict(tile_calls=0, horizontal=0, vertical=0, provisions=0)
    proof = dict(dispatch=dispatch, host=[dict(step=start, **sample())], allocator=[],
                 filter_proof=fixed.cpu_preflight(), route=route)

    def provision(stock):
        factor, tile, reduce = original_tiles(stock)
        check(factor is stock[0] and tile is not stock[1] and reduce is stock[2],
              "Subgroup substitution changed factors or reducer")
        dispatch["provisions"] += 1

        def observed_tile(**kwargs):
            result = tile(**kwargs)
            count = kwargs["inputs"][4].size
            check(0 < count <= 2_000_000 and tuple(result[0].shape) == (count, 17), "Unexpected tile partials")
            dispatch["tile_calls"] += 1
            return result

        return factor, observed_tile, reduce

    def axis_kernel(extent, axis):
        check(extent == (5, size[1], size[0], 3) and axis in fixed.AXES, "Unexpected filter geometry")
        kernel = original_kernel(extent, axis)

        def invoke(**kwargs):
            result = kernel(**kwargs)
            dispatch[axis] += 1
            return result

        return invoke

    def step(session, target, camera):
        result = original_step(session, target, camera)
        i = session.steps
        count = i - start
        check(dispatch["provisions"] == 1 and dispatch["tile_calls"] == count and
              dispatch["horizontal"] == dispatch["vertical"] == (count if route == "fixed" else 0),
              "Per-update tile or forward filter dispatch differs")
        proof["allocator"].append(dict(step=i, **memory(mx)))
        if i % 20 == 0 or i == end:
            proof["host"].append(dict(step=i, **sample()))
        return result

    loss = fixed.make_loss if route == "fixed" else compact.make_loss
    with (patch.object(compact, "make_loss", loss), patch.object(fixed, "kernel", axis_kernel),
          patch.object(tiles, "candidate_kernels", provision), patch.object(DirectionalShapeSession, "step", step)):
        yield proof
    check(require_inherited_lease() == fd and len(proof["allocator"]) == end-start,
          "Lease or update count changed during observed route")


def main():
    fd = require_inherited_lease()
    from phase291_320 import phase403_observe_kitchen_tiles as observer

    if sys.argv[1] == "preview":
        sample()
        observer.observe_preview(fd, *sys.argv[2:])
        sample()
        return
    route, start, telemetry = sys.argv[1:4]
    publish = common.write_report

    def write_report(path, trace):
        check(Path(path) == Path(telemetry) and trace["route"] == "tiles", "Unexpected observer report")
        publish(path, dict(trace, **proof))

    # Select the subgroup route in the inherited observer regardless of the loss.
    with (observed_route(route, int(start), 600, (640, 480)) as proof,
          patch.object(sys, "argv", [sys.argv[0], "tiles", *sys.argv[2:]]),
          patch.object(common, "write_report", write_report)):
        observer.main()


if __name__ == "__main__":
    main()
