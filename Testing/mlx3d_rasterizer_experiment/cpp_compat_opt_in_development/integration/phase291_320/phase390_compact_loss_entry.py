"""Explicit private v4 training entry for the experimental compact loss."""

import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from unittest.mock import patch

CACHE_LIMIT = 6*2**30
OBSERVED_STEPS = (118, 119, 120, 121, 237, 238, 239, 240, 241)


def inherited_lease():
    fd = int(os.environ.get("SPLAT_LEASE_FD", "-1"))
    if fd < 0 or int(os.environ.get("SPLAT_LEASE_PID", "-1")) != os.getppid():
        raise RuntimeError("Compact loss training requires its admitting parent and inherited GPU lease")
    lock = Path.home()/"Library/Caches/SplatApple/gpu-experiment.lock"
    opened, expected = os.fstat(fd), lock.stat()
    if (opened.st_dev, opened.st_ino) != (expected.st_dev, expected.st_ino):
        raise RuntimeError("Compact loss training inherited a different GPU lease inode")
    with lock.open("rb") as probe:
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return fd
    raise RuntimeError("Compact loss training inherited no active GPU lease")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def observe_train(prepared, directional_mean, session_type, trace):
    import numpy as np

    original_train = prepared.train_with_session
    original_worklist = directional_mean._selected_worklist
    original_pullback = directional_mean.pullback
    worklists, calls = [], []
    visited = trace["view_indices"]

    def worklist(*args, **kwargs):
        result = original_worklist(*args, **kwargs)
        work, _, offsets, visits = result
        worklists.append((int(np.count_nonzero(np.diff(offsets))), len(work), visits))
        return result

    def pullback(*args, **kwargs):
        result = original_pullback(*args, **kwargs)
        calls.append(None)
        return result

    def signature(value):
        array = np.asarray(value)
        require(array.dtype == np.float32 and np.isfinite(array).all(), "Invalid installed step output")
        return dict(shape=list(array.shape), dtype=array.dtype.str, sha256=sha256(array.tobytes()).hexdigest())

    class ObservedSession(session_type):
        def step(self, target, camera):
            if not visited:
                trace["start"] = self.steps
            require(self.steps == trace["start"]+len(visited) and not worklists and not calls,
                    "Installed compact loss update began out of sequence")
            view = self.next_view()
            loss, rgb, gradients = result = super().step(target, camera)
            visited.append(view)
            require(self.steps == trace["start"]+len(visited) and len(worklists) <= len(calls) <= 1,
                    "Installed compact loss activity differs")
            if calls:
                trace["pullback_steps"].append(self.steps)
                calls.clear()
            if worklists:
                rows, interactions, visits = worklists.pop()
                require(0 <= rows <= interactions <= visits <= 2_000_000, "Installed replay exceeds its budget")
                if interactions:
                    trace["active_steps"].append(dict(step=self.steps, view=view, rows=rows,
                                                      interactions=interactions, tile_visits=visits))
            if self.steps in OBSERVED_STEPS:
                require(gradients.keys() == set(prepared.codec.FIELDS), "Unexpected installed gradient fields")
                trace["step_outputs"].append(dict(step=self.steps, view=view, outputs={
                    key: signature(value) for key, value in dict(loss=loss, rgb=rgb, **gradients).items()
                }))
            return result

    def train(descriptor, identity, arrays, steps, resume, session_class, renderer):
        require(session_class is session_type and descriptor["version"] == 4, "Unexpected installed trainer")
        with (patch.object(directional_mean, "_selected_worklist", worklist),
              patch.object(directional_mean, "pullback", pullback)):
            result = original_train(descriptor, identity, arrays, steps, resume, ObservedSession, renderer)
        trace["end"] = result[0].steps
        return result

    return train


def allocator(mx):
    sample = dict(active=mx.get_active_memory(), cache=mx.get_cache_memory(), peak=mx.get_peak_memory())
    require(sample["active"]+sample["cache"] <= 13*2**30, "Installed compact loss exceeded 13 GiB live and cache")
    return sample


def main(argv=None):
    from mlx_gs import prepared_train as prepared
    from mlx_gs import prepared_train_streamed as streamed
    from mlx_gs import preview_checkpoint as preview

    cli = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    cli.add_argument("-h", "--help", action="store_true")
    cli.add_argument("--telemetry", type=Path)
    cli.add_argument("--descriptor", type=Path)
    cli.add_argument("--descriptor-sha256")
    cli.add_argument("--validate-only", action="store_true")
    args, rest = cli.parse_known_args(argv)
    if args.help:
        print("Private compact loss opt-in. Optional --telemetry PATH records native training proof.")
        return streamed.main(["--help"])
    if args.descriptor is None or args.descriptor_sha256 is None:
        cli.error("--descriptor and --descriptor-sha256 are required")
    if args.telemetry is not None and (args.validate_only or os.path.lexists(args.telemetry)):
        cli.error("--telemetry requires native training and a fresh output path")
    try:
        raw = preview.read_verified(args.descriptor, args.descriptor_sha256, preview.DESCRIPTOR_LIMIT)
        descriptor = json.loads(raw, object_pairs_hook=preview.unique_object)
        prepared.validate_descriptor(descriptor, streamed=True)
        require(descriptor["version"] == 4 and descriptor["backend"] == "deterministic-sh0-directional-mean-v3",
                "Compact loss requires an authenticated directional v4 descriptor")
        forwarded = ["--descriptor", str(args.descriptor), "--descriptor-sha256", args.descriptor_sha256, *rest]
        if args.validate_only:
            return streamed.main([*forwarded, "--validate-only"])
        fd = inherited_lease()
    except (OSError, ValueError, RuntimeError) as exc:
        cli.exit(1, f"Compact loss preflight failed: {exc}\n")

    import mlx.core as mx
    from mlx_gs.training import deterministic_shape_keyfix, directional_mean
    from mlx_gs.training.compact_loss_experimental import make_loss
    from mlx_gs.training.deterministic_shape_directional import DirectionalShapeSession

    mx.set_cache_limit(CACHE_LIMIT)
    trace = dict(pid=os.getpid(), route="loss-three", view_indices=[], active_steps=[], pullback_steps=[],
                 step_outputs=[], cache_limit_bytes=CACHE_LIMIT)
    original_train = prepared.train_with_session
    training = (observe_train(prepared, directional_mean, DirectionalShapeSession, trace)
                if args.telemetry is not None else original_train)

    def checked_train(spec, identity, arrays, steps, resume, session_class, renderer):
        require(spec == descriptor and session_class is DirectionalShapeSession, "Opt-in trainer changed after authentication")
        return training(spec, identity, arrays, steps, resume, session_class, renderer)

    try:
        with mx.stream(mx.gpu):
            trace["allocator_before"] = allocator(mx)
            loss = make_loss()
            trace["persistent_filter_bytes"] = loss.persistent_weight_bytes
            require(loss.persistent_weight_bytes == 264, "Installed compact-loss filter footprint differs")
            with (patch.object(deterministic_shape_keyfix, "loss_for", loss),
                  patch.object(prepared, "train_with_session", checked_train)):
                status = streamed.main(forwarded)
            trace["allocator_after"] = allocator(mx)
            trace["ending_cache_limit_bytes"] = mx.set_cache_limit(CACHE_LIMIT)
            require(trace["ending_cache_limit_bytes"] == CACHE_LIMIT and inherited_lease() == fd,
                    "Installed compact loss changed its MLX cache limit or GPU lease")
    finally:
        if args.telemetry is not None:
            with args.telemetry.open("x") as stream:
                json.dump(trace, stream, sort_keys=True, allow_nan=False)
                stream.write("\n")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
