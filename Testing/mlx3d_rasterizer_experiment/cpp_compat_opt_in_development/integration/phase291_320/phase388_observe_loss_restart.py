"""Observe cold Room recovery with only the experimental loss substituted."""

from contextlib import redirect_stdout
from hashlib import sha256
from os import getpid
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

CANDIDATE_SHA256 = "f5c14dbbb4441d61a94a45f299f93ecb476411643926444dd37fe60bd6af3531"
SIGNED_STEPS = (118, 119, 120, 121, 237, 238, 239, 240, 241)
SPANS = {(0, 241), (0, 117), (117, 241)}
CACHE_LIMIT = 6*2**30


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from phase140_gpu_lease import require_inherited_lease
    from qualification_common import digest, write_report
    from run_phase297_replay import check, resource
    from run_phase380_directional_room_restart import V4, checkpoint_identity, inputs

    fd = require_inherited_lease()
    route, first, last, telemetry_name, separator, *argv = sys.argv[1:]
    start, end = int(first), int(last)
    telemetry_path = Path(telemetry_name)
    descriptor, storage, spec = inputs()
    candidate = Path(__file__).with_name("phase387_loss_candidate.py")
    check(route in {"v4", "loss-three"} and separator == "--" and (start, end) in SPANS and
          not telemetry_path.exists() and digest(candidate) == CANDIDATE_SHA256 and
          argv[argv.index("--descriptor")+1] == str(descriptor) and
          argv[argv.index("--descriptor-sha256")+1] == V4 and
          argv[argv.index("--prepared")+1] == str(storage), "Invalid Room loss restart child arguments")

    import mlx.core as mx

    from mlx_gs import prepared_train as prepared
    from mlx_gs import prepared_train_streamed as streamed
    from mlx_gs.training import deterministic_shape_keyfix, directional_mean
    from mlx_gs.training.deterministic_shape_directional import DirectionalShapeSession
    from phase291_320.phase387_loss_candidate import make_loss

    visited, active, pullbacks, step_outputs = [], [], [], []
    resources, worklists, pullback_calls = [], [], []
    native_train = prepared.train_with_session
    native_worklist = directional_mean._selected_worklist
    native_pullback = directional_mean.pullback
    native_loss = deterministic_shape_keyfix.loss_for

    def sample_resources(step, point):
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

    def signature(value):
        array = np.asarray(value)
        check(array.dtype == np.float32 and np.isfinite(array).all(), "Invalid observed training output")
        return dict(shape=list(array.shape), dtype=array.dtype.str, sha256=sha256(array.tobytes()).hexdigest())

    class ObservedSession(DirectionalShapeSession):
        def step(self, target, camera):
            check(self.steps == start + len(visited) and not worklists and not pullback_calls,
                  "Room loss restart began out of sequence")
            view = self.next_view()
            loss, image, gradients = result = super().step(target, camera)
            visited.append(view)
            check(self.steps == start + len(visited) and len(worklists) <= len(pullback_calls) <= 1,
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
            if self.steps in SIGNED_STEPS:
                check(gradients.keys() == set(prepared.codec.FIELDS), "Unexpected training gradient fields")
                step_outputs.append(dict(step=self.steps, view=view, outputs={
                    field: signature(value) for field, value in dict(loss=loss, rgb=image, **gradients).items()
                }))
            if self.steps % 60 == 0:
                sample_resources(self.steps, "periodic")
            return result

    def train(descriptor, identity, arrays, steps, resume, session_class, renderer):
        check(descriptor == spec and identity == checkpoint_identity(V4) and steps == end-start and
              (resume is not None) == bool(start) and session_class is DirectionalShapeSession,
              "Room CLI did not reach the authenticated v4 route")
        return native_train(descriptor, identity, arrays, steps, resume, ObservedSession, renderer)

    mx.set_cache_limit(CACHE_LIMIT)
    trace = dict(pid=getpid(), route=route, start=start, end=end, view_indices=visited,
                 active_steps=active, pullback_steps=pullbacks, step_outputs=step_outputs,
                 resources=resources, cache_limit_bytes=CACHE_LIMIT)
    try:
        with mx.stream(mx.gpu):
            sample_resources(start, "before")
            selected_loss = make_loss() if route == "loss-three" else native_loss
            trace["persistent_filter_bytes"] = getattr(selected_loss, "persistent_weight_bytes", 0)
            check(trace["persistent_filter_bytes"] == (264 if route == "loss-three" else 0),
                  "Unexpected persistent loss filter bytes")
            with (patch.object(deterministic_shape_keyfix, "loss_for", selected_loss),
                  patch.object(prepared, "train_with_session", train),
                  patch.object(directional_mean, "_selected_worklist", observe_worklist),
                  patch.object(directional_mean, "pullback", observe_pullback)):
                status = streamed.main(argv)
            sample_resources(end, "after")
            trace["ending_cache_limit_bytes"] = mx.set_cache_limit(CACHE_LIMIT)
            check(trace["ending_cache_limit_bytes"] == CACHE_LIMIT, "Room loss worker cache limit changed")
    finally:
        write_report(telemetry_path, trace)

    order = spec["sampler_order"]
    check(status == 0 and visited == [order[i % len(order)] for i in range(start, end)] and
          require_inherited_lease() == fd, "Room loss CLI failed, changed exposure or lost its lease")


if __name__ == "__main__":
    main()
