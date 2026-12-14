"""Use the immutable archive clock with a verified subgroup renderer on both arms."""

from functools import lru_cache
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from phase140_gpu_lease import require_inherited_lease
    fd = require_inherited_lease()
    import phase426_kitchen_oracle as reference
    import qualification_common as common
    import run_phase332_kitchen_archive_replay as archive
    from phase291_320 import phase392_observe_kitchen_archive as capture
    from phase291_320 import phase412_observe_filter as dispatch
    from run_phase297_replay import check

    seed_text, route, folder, trace, separator, *args = sys.argv[1:]
    seed = int(seed_text)
    check(route in ("compact", "fixed") and separator == "--", "Unexpected quality observer arguments")
    inputs = reference.fixture(seed)
    import mlx.core as mx
    from mlx_gs.training import deterministic_shape as shape, deterministic_shape_keyfix as keyfix

    mx.set_cache_limit(6 * 2**30)
    check(keyfix._backward is shape._backward and shape._backward.__globals__ is vars(shape),
          "Subgroup backward wiring differs")
    clock = archive.TrainingClock()
    original = shape.backward_kernels
    sample = dispatch.sample
    write = common.write_report
    pauses = []

    @lru_cache(maxsize=1)
    def subgroup():
        return dispatch.tiles.candidate_kernels(original())

    def guarded_probe():
        start = perf_counter_ns()
        with clock.pause():
            reading = sample()
        pauses.append(perf_counter_ns() - start)
        return reading

    def publish(path, data):
        if Path(path) == Path(trace):
            check(data["route"] == "loss-three" and len(pauses) == 30, "Unexpected host sample schedule")
            data = dict(data, **proof, host_probe_ns=pauses)
        elif Path(path) == Path(folder) / "archive.json":
            check(data["phase"] == 392 and data["route"] == "loss-three", "Unexpected archive codec")
            data = dict(data, route=route, campaign_phase=427 if seed == 20402 else 428)
        return write(path, data)

    # The internal loss-three slot selects the inherited three-lane VJP on both arms.
    # Dispatch wraps only the selected forward implementation and common subgroup tiles.
    argv = [sys.argv[0], "loss-three", folder, trace, "--", *args]
    with (reference.second.bound_kitchen(*inputs), dispatch.observed_route(route, 0, 600, (640, 480)) as proof,
          patch.object(dispatch, "sample", guarded_probe), patch.object(shape, "backward_kernels", subgroup),
          patch.object(archive, "TrainingClock", return_value=clock),
          patch.object(common, "write_report", publish), patch.object(sys, "argv", argv)):
        capture.main()
    check(require_inherited_lease() == fd and subgroup.cache_info().misses == 1,
          "Unexpected subgroup provisions or lost lease")


if __name__ == "__main__":
    main()
