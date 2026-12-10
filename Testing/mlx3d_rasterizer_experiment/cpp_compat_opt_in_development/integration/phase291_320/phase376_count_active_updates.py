"""Count successful actual directional worklists in the admitted reference."""
from collections import Counter
from json import loads
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from mlx_gs.training.directional_identity import checkpoint_identity


def require(condition, message):
    if not condition:
        raise ValueError(message)


def observe(cli, expected_spec, expected_identity, limit):
    from mlx_gs import prepared_train as prepared
    from mlx_gs import prepared_train_streamed as streamed
    from mlx_gs.training import directional_mean
    from mlx_gs.training.deterministic_shape_directional import DirectionalShapeSession

    original_train = prepared.train_with_session
    original_worklist = directional_mean._selected_worklist
    visited = []
    calls = []
    selected_steps = []

    def record_worklist(*args, **kwargs):
        result = original_worklist(*args, **kwargs)
        work, _, row_offsets, visits = result
        calls.append((int(np.count_nonzero(np.diff(row_offsets))), len(work), visits))
        return result

    class ObservedStep(DirectionalShapeSession):
        def step(self, target, camera):
            require(self.steps == len(visited) and not calls, "Directional observer step mismatch")
            view = self.next_view()
            result = super().step(target, camera)
            require(self.steps == len(visited)+1 and len(calls) <= 1, "Unexpected directional worklist count")
            visited.append(view)
            if calls:
                rows, interactions, visits = calls.pop()
                require(0 <= rows <= interactions <= visits <= 2_000_000, "Unbounded directional worklist")
                if interactions:
                    selected_steps.append(dict(step=self.steps, view=view, rows=rows,
                                               interactions=interactions, tile_visits=visits))
            return result

    def instrumented_train(descriptor, identity, arrays, steps, resume, session_class, renderer):
        require(descriptor == expected_spec and identity == expected_identity and steps == limit and resume is None
                and session_class is DirectionalShapeSession, "Reference did not reach ordinary fresh v4 training")
        return original_train(descriptor, identity, arrays, steps, resume, ObservedStep, renderer)

    with (patch.object(prepared, "train_with_session", instrumented_train),
          patch.object(directional_mean, "_selected_worklist", record_worklist)):
        status = streamed.main(cli)
    order = expected_spec["sampler_order"]
    require(status == 0 and visited == [order[i % len(order)] for i in range(limit)] and not calls,
            "Observer did not complete the exact public exposure")
    counts = Counter(event["view"] for event in selected_steps)
    return dict(active_updates=len(selected_steps), ordinary_updates=limit-len(selected_steps),
                first_active_step=selected_steps[0]["step"] if selected_steps else None,
                last_active_step=selected_steps[-1]["step"] if selected_steps else None,
                peak_selected_rows=max((row["rows"] for row in selected_steps), default=0),
                peak_selected_interactions=max((row["interactions"] for row in selected_steps), default=0),
                peak_directional_tile_visits=max((row["tile_visits"] for row in selected_steps), default=0),
                updates_by_view={str(view): count for view, count in sorted(counts.items())},
                selected_steps=selected_steps)

def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from phase140_gpu_lease import require_inherited_lease
    from qualification_common import write_report
    from run_phase376_directional_full_budget import LIMIT, V4, inputs

    fd = require_inherited_lease()
    descriptor, storage, expected = inputs()
    require(len(sys.argv) >= 3 and sys.argv[2] == "--", "Expected telemetry path and public CLI arguments")
    path = Path(sys.argv[1])
    args = sys.argv[3:]
    require(not path.exists() and args[args.index("--descriptor")+1] == str(descriptor) and
            args[args.index("--prepared")+1] == str(storage) and
            loads(descriptor.read_bytes()) == expected, "Observer input or output differs")
    report = observe(args, expected, checkpoint_identity(V4), LIMIT)
    require(require_inherited_lease() == fd, "Reference child lost its lease")
    write_report(path, report)


if __name__ == "__main__":
    main()
