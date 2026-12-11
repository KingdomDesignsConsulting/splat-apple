"""Observe the installed v4 route without importing checkout modules."""

import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def require_lease():
    fd = int(os.environ.get("SPLAT_LEASE_FD", "-1"))
    if fd < 0 or int(os.environ.get("SPLAT_LEASE_PID", "-1")) != os.getppid():
        raise RuntimeError("Installed GPU worker requires its admitting parent and inherited lease")
    lock = Path.home()/"Library/Caches/SplatApple/gpu-experiment.lock"
    opened, expected = os.fstat(fd), lock.stat()
    if (opened.st_dev, opened.st_ino) != (expected.st_dev, expected.st_ino):
        raise RuntimeError("Installed GPU worker lease inode differs")
    with lock.open("rb") as probe:
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return fd
    raise RuntimeError("Installed GPU worker inherited no active lease")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def observe_resume(argv, trace):
    import numpy as np
    from mlx_gs import prepared_train as prepared
    from mlx_gs import prepared_train_streamed as streamed
    from mlx_gs.training import directional_mean
    from mlx_gs.training.deterministic_shape_directional import DirectionalShapeSession

    visited, active, pullbacks, outputs = (trace[key] for key in
                                           ("view_indices", "active_steps", "pullback_steps", "step_outputs"))
    worklists, calls = [], []
    native_train = prepared.train_with_session
    native_worklist = directional_mean._selected_worklist
    native_pullback = directional_mean.pullback

    def observe_worklist(*args, **kwargs):
        result = native_worklist(*args, **kwargs)
        work, _, offsets, visits = result
        worklists.append((int(np.count_nonzero(np.diff(offsets))), len(work), visits))
        return result

    def observe_pullback(*args, **kwargs):
        result = native_pullback(*args, **kwargs)
        calls.append(None)
        return result

    def signature(value):
        array = np.asarray(value)
        require(array.dtype == np.float32 and np.isfinite(array).all(), "Invalid installed step output")
        return dict(shape=list(array.shape), dtype=array.dtype.str, sha256=sha256(array.tobytes()).hexdigest())

    class ObservedSession(DirectionalShapeSession):
        def step(self, target, camera):
            require(self.steps == 237+len(visited) and not worklists and not calls,
                    "Installed resume left its checkpoint or sampler state")
            view = self.next_view()
            loss, image, gradients = result = super().step(target, camera)
            visited.append(view)
            require(len(worklists) <= len(calls) <= 1 and gradients.keys() == set(prepared.codec.FIELDS),
                    "Unexpected installed gradient or pullback count")
            if calls:
                pullbacks.append(self.steps)
                calls.clear()
            if worklists:
                rows, interactions, visits = worklists.pop()
                require(0 <= rows <= interactions <= visits <= 2_000_000, "Installed worklist exceeds its bound")
                if interactions:
                    active.append(dict(step=self.steps, view=view, rows=rows,
                                       interactions=interactions, tile_visits=visits))
            outputs.append(dict(step=self.steps, view=view, outputs={
                key: signature(value) for key, value in dict(loss=loss, rgb=image, **gradients).items()
            }))
            return result

    def train(descriptor, identity, arrays, steps, resume, session_class, renderer):
        require(descriptor["version"] == 4 and steps == 4 and resume is not None and
                session_class is DirectionalShapeSession, "CLI did not select authenticated installed v4")
        return native_train(descriptor, identity, arrays, steps, resume, ObservedSession, renderer)

    with (patch.object(prepared, "train_with_session", train),
          patch.object(directional_mean, "_selected_worklist", observe_worklist),
          patch.object(directional_mean, "pullback", observe_pullback)):
        status = streamed.main(argv)
    require(status == 0 and visited == [134, 145, 143, 196], "Installed resume failed its expected exposure")


def allocator(mx):
    sample = dict(active=mx.get_active_memory(), cache=mx.get_cache_memory(), peak=mx.get_peak_memory())
    require(sample["active"] + sample["cache"] <= 13*2**30, "Installed process exceeded 13 GiB MLX live and cache")
    return sample


def main():
    fd = require_lease()
    import mlx.core as mx

    mode, telemetry_path, *argv = sys.argv[1:]
    path = Path(telemetry_path)
    limit = 6*2**30
    mx.set_cache_limit(limit)
    trace = dict(pid=os.getpid(), mode=mode, cache_limit_bytes=limit, allocator_before=allocator(mx))
    try:
        if mode == "resume":
            trace.update(view_indices=[], active_steps=[], pullback_steps=[], step_outputs=[])
            observe_resume(argv, trace)
        else:
            require(mode == "preview", "Unexpected installed worker mode")
            from mlx_gs.preview_checkpoint import main as preview

            require(preview(argv) == 0, "Installed corrected preview failed")
        trace["allocator_after"] = allocator(mx)
        trace["ending_cache_limit_bytes"] = mx.set_cache_limit(limit)
        require(trace["ending_cache_limit_bytes"] == limit and require_lease() == fd,
                "Installed worker changed its MLX cache limit or shared lease")
    finally:
        with path.open("x") as stream:
            json.dump(trace, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
