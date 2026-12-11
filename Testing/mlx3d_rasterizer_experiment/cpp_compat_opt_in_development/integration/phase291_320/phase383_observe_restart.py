"""Run one authenticated Room CLI segment with an isolated projection override."""

from contextlib import redirect_stdout
from hashlib import sha256
from os import getpid
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from phase140_gpu_lease import require_inherited_lease
    from phase383_cold_restart import COVERAGE, SPLIT, V4, checkpoint_identity, inputs
    from qualification_common import write_report
    from run_phase297_replay import check, resource

    fd = require_inherited_lease()
    import mlx.core as mx

    from mlx_gs import prepared_train as prepared
    from mlx_gs import prepared_train_streamed as streamed
    from mlx_gs.training import directional_mean
    from mlx_gs.training.deterministic_shape_directional import DirectionalShapeSession
    from phase291_320.phase381_projection_fork import render

    route, first, last, telemetry_name, separator, *argv = sys.argv[1:]
    start, end = int(first), int(last)
    descriptor, storage, spec = inputs()
    telemetry_path = Path(telemetry_name)
    check(separator == "--" and not telemetry_path.exists() and
          (route, start, end) in {(implementation, a, b) for _, implementation, a, b in COVERAGE} and
          argv[argv.index("--descriptor")+1] == str(descriptor) and
          argv[argv.index("--descriptor-sha256")+1] == V4 and
          argv[argv.index("--prepared")+1] == str(storage), "Invalid projection restart child arguments")
    visited, active, pullbacks, step_outputs = [], [], [], []
    resources = []
    worklists = []
    pullback_calls = []
    native_train = prepared.train_with_session
    native_worklist = directional_mean._selected_worklist
    native_pullback = directional_mean.pullback

    def sample_resources(step, point):
        # Keep command diagnostics out of the streamed CLI's JSON stdout.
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
        check(array.dtype == np.float32 and np.isfinite(array).all(), "Nonfinite or non-float32 step output")
        return dict(shape=list(array.shape), dtype=array.dtype.str, sha256=sha256(array.tobytes()).hexdigest())

    class ObservedSession(DirectionalShapeSession):
        def _render(self, params, camera):
            if route == "fork":
                return render(params, camera, directional=True)
            return super()._render(params, camera)

        def step(self, target, camera):
            check(self.steps == start + len(visited) and not worklists and not pullback_calls,
                  "Projection restart observation began out of sequence")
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
            if self.steps > SPLIT:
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
              "Room CLI did not reach the authenticated training route")
        sample_resources(start, "before")
        result = native_train(descriptor, identity, arrays, steps, resume, ObservedSession, renderer)
        sample_resources(end, "after")
        return result

    try:
        with (patch.object(prepared, "train_with_session", train),
              patch.object(directional_mean, "_selected_worklist", observe_worklist),
              patch.object(directional_mean, "pullback", observe_pullback)):
            status = streamed.main(argv)
    finally:
        write_report(telemetry_path, dict(pid=getpid(), route=route, start=start, end=end, view_indices=visited,
                                          active_steps=active, pullback_steps=pullbacks, step_outputs=step_outputs,
                                          resources=resources))
    order = spec["sampler_order"]
    check(status == 0 and visited == [order[i % len(order)] for i in range(start, end)] and
          require_inherited_lease() == fd, "Room CLI segment failed, changed exposure or lost its lease")


if __name__ == "__main__":
    main()
