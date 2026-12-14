"""CPU admission for copy-major, rendering-only Room population tests."""

import argparse
import ast
import os
from pathlib import Path
import sys

import numpy as np

import phase436_renderer_controls as control
from phase291_320 import phase442_population_probe as probe
from qualification_common import HERE, ROOT, digest, write_report
from run_phase297_replay import check

CONTRACT = "phase291_320/PHASE441_445_RENDER_POPULATION_CONTRACT.md"
OBSERVER = "phase442_population_probe"
PROBE = "phase415_installed_filter_probe"
PROBE_SHA = "d5d89d81b5060d1fa9e843c5d479c5bf131359937a7cad7f5e65574ff3f65659"
EXTRA = (f"phase291_320/{OBSERVER}.py", f"phase291_320/{PROBE}.py")
SOURCES = tuple(dict.fromkeys((*control.SOURCES, *EXTRA, Path(__file__).name, CONTRACT)))
preview = control.coverage.preview


def admit(copies, estimate):
    from mlx_gs.training.bounded_tiles_keyfix import checked_interaction_count

    check(type(copies) is int and 0 < probe.BASE*copies <= preview.codec.MAX_ROWS, "Population outside codec")
    nominal = checked_interaction_count(estimate["nominal"]*copies, probe.LIMIT)
    padded = estimate["padded_two_pixels"]*copies
    check(0 < nominal <= padded < 1_800_000, "Insufficient padded headroom")
    return nominal, padded


def cpu_proof():
    from mlx_gs.training.bounded_tiles_keyfix import checked_interaction_count

    source = ROOT / "mlx_gs/training/bounded_tiles.py"
    tree = ast.parse(source.read_bytes())
    limits = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
              if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
              and node.targets[0].id in ("MAX_POINTS", "MAX_INTERACTIONS")}
    check(limits == {"MAX_POINTS": 100_000, "MAX_INTERACTIONS": probe.LIMIT} and
          preview.codec.MAX_ROWS == 100_000 and preview.MAX_SIDE == 1024 and
          digest(HERE / EXTRA[1]) == PROBE_SHA and checked_interaction_count(probe.LIMIT, probe.LIMIT) == 2_000_000,
          "Renderer, codec, observer or interaction limits changed")
    rejected = []
    for name, count, nominal, padded, reason in (
        ("population", 25, 1, 2, ValueError), ("actual", 1, 2_000_001, 2_000_001, MemoryError),
        ("negative", 1, -1, 1, MemoryError), ("headroom", 1, 1_799_999, 1_800_000, ValueError)):
        try:
            admit(count, dict(nominal=nominal, padded_two_pixels=padded))
        except reason:
            rejected.append(name)
        else:
            raise ValueError(f"Accepted {name} negative control")
    canonical, below, stopped = probe.reference(range(19))
    shuffled = probe.reference([0, 2, 1, *range(3, 19)])[0]
    margin = float(np.max(np.abs(canonical-shuffled)))
    check(below == stopped == 289 and margin > .1, "Tiny oracle is insensitive to early stop or tie order")
    return dict(rejected=rejected, limits=limits, changed_order_max_abs=margin,
                reference_sha256=probe.sha(canonical), tolerance=probe.TOL)


def binding(root):
    diagnostic = cpu_proof()
    approved, _, _ = control.controls(root)
    checkpoint, descriptors, original = control.coverage.fixture("room", root)
    header, arrays = preview.codec.load(checkpoint, descriptors[0]["identity"])
    check(header["population"] == probe.BASE and header["steps"] == 241 and len(arrays) == 19 and
          digest(checkpoint) == original["checkpoint_sha256"], "Unchanged Room endpoint required")
    params = {key: arrays["parameter_"+key] for key in preview.codec.FIELDS}
    signatures = {row["phase394_case"]: row["signature"] for row in approved["all_cases"] if row["scene"] == "room"}
    schedules = {}
    for stage, (count, indices) in probe.STAGES.items():
        target = probe.copies(params, count)
        fields = {str(n): {k: probe.sha(v) for k, v in values.items()} for n, values in ((1, params), (count, target))}
        cases = []
        for index in indices:
            case = original["cases"][index]
            descriptor = descriptors[index]
            projection = control.coverage.estimate(target, descriptor["camera"])
            nominal, padded = admit(count, case["cpu_interactions"])
            signature = signatures[case["name"]]
            check(projection == dict(nominal=nominal, padded_two_pixels=padded) and
                  signature["interactions"]*count == nominal and descriptor["camera"]["role"] == "train" and
                  control.coverage.identity(descriptor) == case["descriptor_sha256"],
                  "Projected workload or historical count differs")
            cases.append(dict(case=index, copies=count, population=count*probe.BASE, size=case["size"],
                              descriptor_sha256=case["descriptor_sha256"], signature=signature, fields=fields,
                              expected=nominal, padded=case["cpu_interactions"]["padded_two_pixels"], projected=projection))
        schedules[stage] = dict(stage=stage, cases=cases)
    proof = dict(cpu=diagnostic, wheel_sha256=approved["wheel_sha256"], parent=control.coverage.identity(approved),
                 checkpoint_sha256=original["checkpoint_sha256"], schedules=schedules,
                 historical_endpoints={row["scene"]: row["checkpoint_sha256"] for row in approved["all_cases"]})
    return proof, checkpoint, descriptors


def report(controls):
    return dict(phase="441", status="PASS", proof=controls[0], source_sha256={key: digest(HERE / key) for key in SOURCES},
                source_image_reads=0, packed_target_reads=0, dev_reads=0, final_reads=0, training_updates=0)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    check(not os.path.lexists(args.out), "Fresh preflight required")
    with control.environment() as root:
        evidence = report(binding(root))
        check("mlx.core" not in sys.modules, "CPU control imported MLX")
        write_report(args.out, evidence)


if __name__ == "__main__":
    main()
