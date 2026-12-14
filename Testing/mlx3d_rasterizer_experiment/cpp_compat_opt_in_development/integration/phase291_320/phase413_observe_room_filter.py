"""Observe Room updates and the corrected training-camera preview."""

from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phase140_gpu_lease import require_inherited_lease
from phase291_320 import phase388_observe_loss_restart as training, phase403_observe_kitchen_tiles as public
from phase291_320.phase412_observe_filter import observed_route, sample, tiles
import qualification_common as common
from run_phase297_replay import check
import run_phase376_directional_full_budget as kitchen
import run_phase380_directional_room_restart as room


def main():
    fd = require_inherited_lease()
    if sys.argv[1] == "preview":
        sample()
        with patch.object(kitchen, "CAMERA", room.CAMERA):
            public.observe_preview(fd, *sys.argv[2:])
        sample()
        return

    route, start, end, telemetry = sys.argv[1:5]
    check(route == "fixed" and int(start) in (0, 117) and int(end) == room.LIMIT == 241,
          "Unexpected Room filter route or interval")
    import mlx.core as mx
    from mlx_gs.training import deterministic_shape as shape

    mx.set_cache_limit(6 * 2**30)
    publish = common.write_report

    def write_report(path, trace):
        check(Path(path) == Path(telemetry) and trace["route"] == "loss-three", "Unexpected Room observer report")
        publish(path, dict(trace, **proof))

    with (observed_route(route, int(start), int(end), (384, 256)) as proof, mx.stream(mx.gpu)):
        kernels = tiles.candidate_kernels(shape.backward_kernels())
        with (patch.object(shape, "backward_kernels", lambda: kernels),
              patch.object(sys, "argv", [sys.argv[0], "loss-three", *sys.argv[2:]]),
              patch.object(common, "write_report", write_report)):
            training.main()


if __name__ == "__main__":
    main()

