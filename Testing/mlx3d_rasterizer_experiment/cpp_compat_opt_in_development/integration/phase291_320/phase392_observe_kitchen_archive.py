"""Archive genuine Phase 389 Kitchen updates with a paused logical training clock."""

from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import phase389_observe_loss_training as original


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from phase140_gpu_lease import require_inherited_lease
    from phase383_projection_cost import array_signature, materialize, step_signature
    from phase392_kitchen_training import STEPS, initial_state, kitchen
    from qualification_common import digest, write_report
    from run_phase164_dense import memory
    from run_phase297_replay import check
    from run_phase332_kitchen_archive_replay import TrainingClock, checkpoint_state, digest_arrays
    from run_phase337_prepared_process_restart import read

    fd = require_inherited_lease()
    route, archive_name, trace_name, separator, *args = sys.argv[1:]
    check(separator == "--" and route in ("v4", "loss-three"), "Unexpected archive training arguments")
    archive = Path(archive_name)
    archive.mkdir(mode=0o700)
    (archive / "checkpoints").mkdir(mode=0o700)
    trace_path = Path(trace_name)
    descriptor, storage, spec = kitchen.inputs()
    prepared_initial = initial_state(descriptor, storage)
    geometry_sha = read(storage / "manifest.json")["geometry_sha256"]

    import mlx.core as mx
    from mlx_gs import prepared_train as prepared

    native_train = prepared.train_with_session
    clock = TrainingClock()
    origin = None
    clock_calls = 0
    rows = []

    def native_timer():
        nonlocal origin, clock_calls
        stamp = clock()
        if clock_calls == 0:
            origin = stamp
        clock_calls += 1
        return stamp

    def audited_train(descriptor, identity, arrays, steps, resume, session_class, renderer):
        check(descriptor == spec and identity == kitchen.checkpoint_identity(kitchen.V4) and
              steps == kitchen.LIMIT and resume is None, "Literal v4 training did not start from frozen initialization")

        class ArchivedSession(session_class):
            def __init__(self, *init_args, **init_kwargs):
                super().__init__(*init_args, **init_kwargs)
                materialize(mx, self)
                when = clock() - origin
                with clock.pause():
                    values = [np.asarray(self.params[field]) for field in kitchen.codec.FIELDS]
                    live = dict(step=0, checkpoint=None, checkpoint_sha256=None, tensor_count=5,
                                parameter_sha256={name: sha256(value.tobytes()).hexdigest()
                                                  for name, value in zip(kitchen.codec.FIELDS, values, strict=True)},
                                state_sha256=digest_arrays(np, values))
                    check(self.steps == 0 and live == prepared_initial, "Cold initialized arrays differ")
                    rows.append(dict(live, observed_seconds=when))

            def step(self, target, camera):
                outputs = super().step(target, camera)
                if self.steps in STEPS:
                    # The original update already evaluates state and Adam at every step.
                    materialize(mx, self, outputs)
                    when = clock() - origin
                    with clock.pause():
                        step = self.steps
                        relative = f"checkpoints/step-{step:04d}.splat"
                        path = archive / relative
                        self.save(path)
                        header, saved = kitchen.codec.load(path, self.identity)
                        observed = {field: array_signature(value) for field, value in saved.items()}
                        check(step == header["steps"] == STEPS[len(rows)] and self.seed == spec["seed"] and
                              list(self.sampler_order) == spec["sampler_order"] and len(saved) == 19 and
                              when > rows[-1]["observed_seconds"] and observed == step_signature(outputs, self)["tensors"],
                              "Snapshot did not capture the synchronized live training tensors")
                        rows.append(dict(step=step, observed_seconds=when, checkpoint=relative,
                                         checkpoint_sha256=digest(path), tensor_count=19,
                                         state_sha256=checkpoint_state(np, saved, step)))
                        memory(mx)
                return outputs

        with patch.object(prepared, "perf_counter", native_timer):
            return native_train(descriptor, identity, arrays, steps, resume, ArchivedSession, renderer)

    argv = [sys.argv[0], "kitchen", route, str(trace_path), "--", *args]
    with patch.object(prepared, "train_with_session", audited_train), patch.object(sys, "argv", argv):
        original.main()
    trace = read(trace_path)
    receipt = read(Path(args[args.index("--out") + 1]) / "receipt.json")
    setup = trace["filter_setup_ns"]
    check(clock_calls == 2 and setup >= 0 and tuple(row["step"] for row in rows) == STEPS and
          rows[-1]["observed_seconds"] <= receipt["training_seconds"] and require_inherited_lease() == fd,
          "Literal archive run did not complete the frozen segmented clock")
    for row in rows:
        row["observed_seconds"] += setup / 1e9
    write_report(archive / "archive.json", dict(phase=392, scene="kitchen", route=route, identity=receipt["identity"],
                 descriptor_sha256=kitchen.V4, prepared_sha256=kitchen.STORE, geometry_sha256=geometry_sha,
                 seed=spec["seed"], rows=rows, filter_setup_ns=setup,
                 training_seconds=receipt["training_seconds"] + setup / 1e9,
                 archive_capture_excluded_seconds=clock.excluded,
                 training_reads=len(trace["view_indices"]), development_reads=0, final_reads=0))


if __name__ == "__main__":
    main()
