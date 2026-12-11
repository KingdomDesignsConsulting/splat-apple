"""Observe complete v4 trajectories with matched training-time instrumentation."""

from contextlib import redirect_stdout
from os import getpid
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from .phase388_observe_loss_restart import CACHE_LIMIT, CANDIDATE_SHA256


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from phase140_gpu_lease import require_inherited_lease
    from qualification_common import digest, write_report
    from run_phase164_dense import memory
    from run_phase297_replay import check, resource
    from run_phase376_directional_full_budget import (
        CAMERA as KITCHEN_CAMERA, LIMIT as KITCHEN_LIMIT, V4 as KITCHEN_V4, inputs as kitchen_inputs,
    )
    from run_phase380_directional_room_restart import (
        CAMERA as ROOM_CAMERA, LIMIT as ROOM_LIMIT, V4 as ROOM_V4, inputs as room_inputs,
    )

    fd = require_inherited_lease()
    scene, route, telemetry_name, separator, *argv = sys.argv[1:]
    scenes = {
        "kitchen": (KITCHEN_CAMERA, KITCHEN_LIMIT, KITCHEN_V4, kitchen_inputs),
        "room": (ROOM_CAMERA, ROOM_LIMIT, ROOM_V4, room_inputs),
    }
    check(scene in scenes and route in {"v4", "loss-three"} and separator == "--",
          "Invalid long loss comparison arguments")
    camera, end, identity_sha, inputs = scenes[scene]
    descriptor, storage, spec = inputs()
    telemetry_path = Path(telemetry_name)
    candidate = Path(__file__).with_name("phase387_loss_candidate.py")
    check(not telemetry_path.exists() and digest(candidate) == CANDIDATE_SHA256 and
          argv[argv.index("--descriptor")+1] == str(descriptor) and
          argv[argv.index("--descriptor-sha256")+1] == identity_sha and
          argv[argv.index("--prepared")+1] == str(storage) and
          argv[argv.index("--preview-camera")+1] == camera and
          "--resume" not in argv and "--resume-sha256" not in argv, "Long loss comparison inputs differ")

    import mlx.core as mx

    from mlx_gs import prepared_train as prepared
    from mlx_gs import prepared_train_streamed as streamed
    from mlx_gs.training import deterministic_shape_keyfix, directional_mean
    from mlx_gs.training.deterministic_shape_directional import DirectionalShapeSession
    from mlx_gs.training.directional_identity import checkpoint_identity
    from phase291_320.phase387_loss_candidate import make_loss

    visited, active, pullbacks = [], [], []
    resources, worklists, pullback_calls = [], [], []
    native_train = prepared.train_with_session
    native_worklist = directional_mean._selected_worklist
    native_pullback = directional_mean.pullback
    native_loss = deterministic_shape_keyfix.loss_for

    def sample_system(step, point):
        # Host probes run outside train_with_session's measurement.
        with redirect_stdout(sys.stderr):
            snapshot = resource(mx)
        resources.append(dict(step=step, point=point, **snapshot))

    def observe_worklist(*args, **kwargs):
        result = native_worklist(*args, **kwargs)
        work, _, offsets, visits = result
        worklists.append((int(np.count_nonzero(np.diff(offsets))), len(work), visits))
        return result

    def observe_pullback(*args, **kwargs):
        result = native_pullback(*args, **kwargs)
        pullback_calls.append(None)
        return result

    class ObservedSession(DirectionalShapeSession):
        def step(self, target, camera):
            check(self.steps == len(visited) and not worklists and not pullback_calls,
                  "Long comparison update began out of sequence")
            view = self.next_view()
            result = super().step(target, camera)
            visited.append(view)
            check(self.steps == len(visited) and len(worklists) <= len(pullback_calls) <= 1,
                  "Unexpected directional worklist or pullback count")
            if pullback_calls:
                pullbacks.append(self.steps)
                pullback_calls.clear()
            if worklists:
                rows, interactions, visits = worklists.pop()
                check(0 <= rows <= interactions <= visits <= 2_000_000, "Unbounded directional worklist")
                if interactions:
                    active.append(dict(step=self.steps, view=view, rows=rows,
                                       interactions=interactions, tile_visits=visits))
            if self.steps % 120 == 0:
                resources.append(dict(step=self.steps, point="periodic", allocator=memory(mx)))
            return result

    def train(descriptor, identity, arrays, steps, resume, session_class, renderer):
        check(descriptor == spec and identity == checkpoint_identity(identity_sha) and steps == end and
              resume is None and session_class is DirectionalShapeSession,
              "Long loss comparison did not reach the original v4 training route")
        return native_train(descriptor, identity, arrays, steps, resume, ObservedSession, renderer)

    mx.set_cache_limit(CACHE_LIMIT)
    trace = dict(pid=getpid(), scene=scene, route=route, start=0, end=end, view_indices=visited,
                 active_steps=active, pullback_steps=pullbacks, resources=resources, cache_limit_bytes=CACHE_LIMIT)
    try:
        with mx.stream(mx.gpu):
            sample_system(0, "before")
            if route == "loss-three":
                start_ns = perf_counter_ns()
                selected_loss = make_loss()
                trace["filter_setup_ns"] = perf_counter_ns() - start_ns
            else:
                selected_loss = native_loss
                trace["filter_setup_ns"] = 0
            trace["persistent_filter_bytes"] = getattr(selected_loss, "persistent_weight_bytes", 0)
            check(trace["persistent_filter_bytes"] == (264 if route == "loss-three" else 0),
                  "Unexpected persistent loss filter bytes")
            with (patch.object(deterministic_shape_keyfix, "loss_for", selected_loss),
                  patch.object(prepared, "train_with_session", train),
                  patch.object(directional_mean, "_selected_worklist", observe_worklist),
                  patch.object(directional_mean, "pullback", observe_pullback)):
                status = streamed.main(argv)
            sample_system(end, "after")
            trace["ending_cache_limit_bytes"] = mx.set_cache_limit(CACHE_LIMIT)
            check(trace["ending_cache_limit_bytes"] == CACHE_LIMIT, "Long loss worker cache limit changed")
    finally:
        write_report(telemetry_path, trace)

    order = spec["sampler_order"]
    check(status == 0 and visited == [order[i % len(order)] for i in range(end)] and
          require_inherited_lease() == fd, "Long loss CLI failed, changed exposure or lost its lease")


if __name__ == "__main__":
    main()
