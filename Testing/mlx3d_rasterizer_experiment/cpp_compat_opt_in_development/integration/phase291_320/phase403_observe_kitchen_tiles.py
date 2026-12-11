"""Observe the actual prepared Kitchen CLI with a fixed opt-in tile route."""

from contextlib import redirect_stdout
import json
from os import getpid
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np


def observe_preview(fd, telemetry_name, separator, *argv):
    """Guard the unchanged public preview CLI in its separate cold process."""
    from phase140_gpu_lease import require_inherited_lease
    from qualification_common import write_report
    from run_phase297_replay import check, resource
    from run_phase376_directional_full_budget import CAMERA

    path = Path(telemetry_name)
    check(separator == "--" and not path.exists() and require_inherited_lease() == fd,
          "Unexpected cold Kitchen preview arguments or lease")

    import mlx.core as mx
    from mlx_gs import preview_checkpoint as preview

    descriptor = json.loads(preview.read_verified(Path(argv[argv.index("--descriptor")+1]),
                                                   argv[argv.index("--descriptor-sha256")+1],
                                                   preview.DESCRIPTOR_LIMIT))
    preview.validate_descriptor(descriptor)
    check(descriptor["camera"]["role"] == "train" and descriptor["camera"]["id"] == CAMERA,
          "Cold Kitchen preview must use the frozen training camera")
    limit = 6 * 2**30
    mx.set_cache_limit(limit)
    trace = dict(pid=getpid(), mode="cold-preview", cache_limit_bytes=limit, resources=[])
    try:
        with redirect_stdout(sys.stderr):
            trace["resources"].append(resource(mx))
        with mx.stream(mx.gpu):
            check(preview.main(argv) == 0, "Cold public Kitchen preview failed")
        with redirect_stdout(sys.stderr):
            trace["resources"].append(resource(mx))
        trace["ending_cache_limit_bytes"] = mx.set_cache_limit(limit)
        check(trace["ending_cache_limit_bytes"] == limit and require_inherited_lease() == fd,
              "Cold preview cache limit or GPU lease changed")
    finally:
        write_report(path, trace)


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from phase140_gpu_lease import require_inherited_lease
    from phase383_projection_cost import array_signature
    from qualification_common import digest, write_report
    from run_phase164_dense import memory
    from run_phase297_replay import check, resource
    from run_phase332_kitchen_archive_replay import TrainingClock
    from run_phase376_directional_full_budget import CAMERA, LIMIT, V4, checkpoint_identity, inputs

    from phase403_kitchen_sustained_tiles import BASE_TILE_SHA, CANDIDATE_FILE, CANDIDATE_SHA, COLD_START, SIGNED_STEPS, TILE_SHA
    from phase291_320 import phase401_raster_subgroup_liveness as candidate
    from phase291_320.phase387_loss_candidate import make_loss

    fd = require_inherited_lease()
    if sys.argv[1] == "preview":
        observe_preview(fd, *sys.argv[2:])
        return
    route, start_text, telemetry_name, separator, *argv = sys.argv[1:]
    start = int(start_text)
    descriptor, storage, spec = inputs()
    telemetry_path = Path(telemetry_name)

    def flag(name):
        return argv[argv.index(name)+1]

    check(route in ("compact", "tiles") and start in (0, COLD_START) and
          (not start or route == "tiles") and separator == "--" and not telemetry_path.exists() and
          Path(candidate.__file__).name == CANDIDATE_FILE and digest(Path(candidate.__file__)) == CANDIDATE_SHA and
          flag("--descriptor") == str(descriptor) and flag("--descriptor-sha256") == V4 and
          flag("--prepared") == str(storage) and flag("--preview-camera") == CAMERA and
          flag("--steps") == str(LIMIT - start) and
          ("--resume" in argv) == ("--resume-sha256" in argv) == bool(start),
          "Invalid sustained Kitchen CLI route, fixture or interval")
    resume_sha = flag("--resume-sha256") if start else None
    if start:
        check(digest(Path(flag("--resume"))) == resume_sha, "Cold Kitchen prefix differs before CLI dispatch")

    import mlx.core as mx
    from mlx_gs import prepared_train as prepared
    from mlx_gs import prepared_train_streamed as streamed
    from mlx_gs.training import deterministic_shape as shape, deterministic_shape_keyfix as keyfix, directional_mean
    from mlx_gs.training.deterministic_shape_directional import DirectionalShapeSession

    visited, active, pullbacks, scenes, outputs = [], [], [], [], []
    backward_calls, worklists, pullback_calls, resources = [], [], [], []
    native_train = prepared.train_with_session
    native_worklist = directional_mean._selected_worklist
    native_pullback = directional_mean.pullback
    native_backward = keyfix._backward
    native_kernel_factory = shape.backward_kernels
    cache_limit = 6 * 2**30
    clock = TrainingClock()
    prefixes = []

    def sample_system(step, point):
        with redirect_stdout(sys.stderr):
            snapshot = resource(mx)
        resources.append(dict(step=step, point=point, **snapshot))

    def observed_backward(projected, cotangent, projection_inputs, view, ids, offsets, spec_arg, clamped):
        backward_calls.append((ids.size, offsets.size - 1))
        return native_backward(projected, cotangent, projection_inputs, view, ids, offsets, spec_arg, clamped)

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
            check(self.steps == start + len(visited) and not (backward_calls or worklists or pullback_calls),
                  "Sustained Kitchen update started out of order")
            view = self.next_view()
            loss, image, gradients = result = super().step(target, camera)
            visited.append(view)
            check(self.steps == start + len(visited) and len(backward_calls) <= 1 and
                  len(worklists) <= len(pullback_calls) <= 1, "Unexpected Kitchen backward dispatch count")
            slots, tiles = backward_calls.pop() if backward_calls else (0, 0)
            check(0 <= slots <= 2_000_000 and 0 <= tiles <= 4096 and bool(slots) == bool(tiles),
                  "Kitchen backward exceeded the frozen plan bounds")
            scenes.append(dict(step=self.steps, slots=slots, tiles=tiles))
            if pullback_calls:
                pullbacks.append(self.steps)
                pullback_calls.clear()
            if worklists:
                rows, interactions, visits = worklists.pop()
                check(0 <= rows <= interactions <= visits <= 2_000_000, "Unbounded Kitchen directional worklist")
                if interactions:
                    active.append(dict(step=self.steps, view=view, rows=rows,
                                       interactions=interactions, tile_visits=visits))
            if self.steps in SIGNED_STEPS:
                check(gradients.keys() == set(prepared.codec.FIELDS), "Unexpected Kitchen training gradient fields")
                outputs.append(dict(step=self.steps, view=view, fields={
                    key: array_signature(value) for key, value in dict(loss=loss, rgb=image, **gradients).items()
                }))
            if self.steps == COLD_START and start == 0:
                # The real update has already materialized optimizer state.
                # Exclude only prefix serialization and hashing from both arms.
                with clock.pause():
                    prefix = telemetry_path.with_name(telemetry_path.stem + "-step119.splat")
                    check(not prefix.exists() and not prefixes, "Sustained prefix output already exists")
                    self.save(prefix)
                    prefixes.append(digest(prefix))
            if self.steps % 120 == 0:
                resources.append(dict(step=self.steps, point="periodic", allocator=memory(mx)))
            return result

    def train(descriptor, identity, arrays, steps, resume, session_class, renderer):
        check(descriptor == spec and identity == checkpoint_identity(V4) and steps == LIMIT-start and
              (resume is not None) == bool(start) and session_class is DirectionalShapeSession,
              "Sustained CLI did not reach its authenticated v4 route")
        return native_train(descriptor, identity, arrays, steps, resume, ObservedSession, renderer)

    mx.set_cache_limit(cache_limit)
    trace = dict(pid=getpid(), route=route, start=start, end=LIMIT, resume_sha256=resume_sha,
                 view_indices=visited, active_steps=active, pullback_steps=pullbacks, backward_steps=scenes,
                 signed_steps=outputs, resources=resources, cache_limit_bytes=cache_limit, tile_source_sha256=TILE_SHA,
                 route_tile_source_sha256=TILE_SHA if route == "tiles" else BASE_TILE_SHA)
    try:
        with mx.stream(mx.gpu):
            sample_system(start, "before")
            setup_start = perf_counter_ns()
            compact = make_loss()
            frozen = native_kernel_factory()
            kernels = candidate.candidate_kernels(frozen) if route == "tiles" else frozen
            trace["setup_ns"] = perf_counter_ns() - setup_start
            check(compact.persistent_weight_bytes == 264, "Frozen compact filter allocation differs")
            with (patch.object(keyfix, "loss_for", compact),
                  patch.object(shape, "backward_kernels", new=lambda: kernels),
                  patch.object(keyfix, "_backward", observed_backward),
                  patch.object(prepared, "perf_counter", clock),
                  patch.object(prepared, "train_with_session", train),
                  patch.object(directional_mean, "_selected_worklist", observe_worklist),
                  patch.object(directional_mean, "pullback", observe_pullback)):
                status = streamed.main(argv)
            sample_system(LIMIT, "after")
            trace["ending_cache_limit_bytes"] = mx.set_cache_limit(cache_limit)
            check(trace["ending_cache_limit_bytes"] == cache_limit and
                  shape.backward_kernels is native_kernel_factory,
                  "Sustained worker did not restore the original kernel factory")
    finally:
        trace.update(prefix_checkpoint_sha256=prefixes[0] if prefixes else None,
                     prefix_capture_excluded_seconds=clock.excluded)
        write_report(telemetry_path, trace)

    order = spec["sampler_order"]
    check(status == 0 and len(prefixes) == int(start == 0) and
          visited == [order[i % len(order)] for i in range(start, LIMIT)] and
          require_inherited_lease() == fd, "Sustained Kitchen CLI changed exposure or lost its lease")


if __name__ == "__main__":
    main()
