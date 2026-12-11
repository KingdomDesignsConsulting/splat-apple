"""Synthetic CPU parity and lazy-graph witness for the direct RGB pullback."""

from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
import json
import re

from . import phase387_loss_candidate as compact
from . import phase395_loss_candidate as direct


def main():
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    import numpy as np

    if version("mlx") != "0.32.4":
        raise ValueError("The direct cotangent association is pinned to MLX 0.32.4.")

    rng = np.random.default_rng(395)
    cases = []

    def compare(image, target, name):
        image, target = (mx.array(value, dtype=mx.float32) for value in (image, target))
        baseline, candidate = (mx.value_and_grad(loss, argnums=(0, 1))(image, target) for loss in losses)
        mx.eval(baseline, candidate)
        left, right = [
            [np.asarray(value).tobytes() for value in (score, *gradients)]
            for score, gradients in (baseline, candidate)
        ]
        cases.append(dict(
            shape=list(image.shape), case=name,
            loss_bytes_equal=left[0] == right[0],
            image_cotangent_bytes_equal=left[1] == right[1],
            target_cotangent_bytes_equal=left[2] == right[2],
            target_cotangent_is_zero=not np.any(np.asarray(candidate[1][1])),
            image_cotangent_sha256=sha256(right[1]).hexdigest(),
        ))

    def graph(loss):
        score, gradient = mx.value_and_grad(loss)(graph_image, graph_target)
        output = StringIO()
        mx.export_to_dot(output, score, gradient)
        return Counter(re.findall(r'label ="([^"]+)", shape=rectangle', output.getvalue()))

    with mx.stream(mx.cpu):
        losses = (compact.make_loss(), direct.make_loss())
        for height, width in ((1, 1), (1, 17), (17, 1), (2, 3), (10, 11), (11, 10),
                              (11, 11), (21, 27), (256, 384)):
            shape = (height, width, 3)
            compare(rng.random(shape, dtype=np.float32), rng.random(shape, dtype=np.float32), "seeded_random")
        shape = (5, 13, 3)
        values = rng.random(shape, dtype=np.float32)
        compare(values, values, "identical")
        compare(np.resize(np.array([0., -0.], np.float32), shape), np.zeros(shape, np.float32), "signed_zero")
        compare(rng.normal(size=shape).astype(np.float32), values, "local_sign")
        compare(rng.uniform(-4., 4., size=shape).astype(np.float32), values, "high_range")

        rejected = 0
        for a, b in (((1, 2, 1), (1, 2, 1)), ((1, 2, 3, 3), (1, 2, 3, 3)), ((1, 2, 3), (2, 2, 3))):
            try:
                losses[1](mx.zeros(a), mx.zeros(b))
            except ValueError:
                rejected += 1
        graph_image, graph_target = (mx.array(rng.random((21, 27, 3), dtype=np.float32)) for _ in range(2))
        baseline_graph, candidate_graph = (graph(loss) for loss in losses)

    matched = all(all(row[key] for key in ("loss_bytes_equal", "image_cotangent_bytes_equal",
                                           "target_cotangent_bytes_equal", "target_cotangent_is_zero"))
                  for row in cases)
    passed = (matched and rejected == 3 and
              baseline_graph["Concatenate"] == candidate_graph["Concatenate"] + 1 and
              baseline_graph["Convolution"] == candidate_graph["Convolution"] == 4)
    print(json.dumps(dict(
        phase=395, device=str(mx.default_device()), mlx_version=version("mlx"),
        cases=cases, bad_shapes_rejected=rejected, pass_all=passed,
        lazy_graph_baseline_only=dict(baseline_graph - candidate_graph),
        lazy_graph_candidate_only=dict(candidate_graph - baseline_graph),
        convolution_nodes=[baseline_graph["Convolution"], candidate_graph["Convolution"]],
        budget_scope="Logical lazy graph nodes, not native allocation or execution counts.",
    ), sort_keys=True, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
