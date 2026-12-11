"""Compare a reduced image-loss adjoint using the frozen Phase 386 worker."""
from hashlib import sha256
import json
import os
from pathlib import Path
from unittest.mock import patch

import phase386_loss_work as previous
from qualification_common import HERE, digest
from run_phase297_replay import check
from run_phase334_kitchen_final import GPU_CEILING

STAGE = "387"
WORKLOAD = "loss-backward"
REPORT_SHA = "7ae096e40faae4a4e9d26296c0e909f3c3590a531dd202c48aae040157dc1c98"
CANDIDATE = "phase291_320/phase387_loss_candidate.py"
ACTIVE_MOMENTS = (0, 2, 4)
SOURCES = tuple(dict.fromkeys(("phase387_loss_work.py", CANDIDATE, *previous.SOURCES,
                              "run_phase386_loss_work.py")))


def prior_binding():
    from mlx_gs.training import practical_checkpoint as codec

    path = Path(os.environ["PHASE387_P386_REPORT"]).resolve(strict=True)
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == REPORT_SHA, "Frozen Phase 386 supervisor report differs")
    report = json.loads(raw)
    archive = path.with_name(path.stem + "_artifacts")
    manifest = report["manifest"]
    check(report["phase"] == "386" and report["status"] == "PASS" and report["executed_verified"] == 2 and
          report["reused"] == 0 and report["peak_admitted_pct"] <= GPU_CEILING == 15 and
          report["matrix"]["exact_gate"] and not report["matrix"]["cost_gate"] and
          json.loads((archive / "manifest.json").read_bytes()) == manifest and
          all(digest(HERE / name) == manifest["scripts"][name] for name in previous.SOURCES),
          "Prior loss accuracy, cost disposition or source binding differs")
    expected_jobs = previous.jobs()
    scenes = {}
    for row in report["workers"]:
        result = row["result"]
        case_job = result["job"]
        scene = case_job["scene"]
        receipt = row["checkpoint"]
        base = archive / row["name"]
        worker_json = base.with_suffix(".json")
        check(case_job in expected_jobs and receipt["job"] == case_job and receipt["manifest"] == manifest and
              receipt["gate"]["ceiling"] == GPU_CEILING and receipt["free_memory_pct"] >= 20 and
              receipt["returncode"] == 0 and json.loads(base.with_suffix(".checkpoint.json").read_bytes()) == receipt and
              digest(base.with_suffix(".log")) == receipt["log_sha"] and digest(worker_json) == receipt["report_sha"] and
              json.loads(worker_json.read_bytes()) == result and result["status"] == "PASS" and
              result["result"] == report["matrix"]["scenes"][scene], "Phase 386 cost worker receipt differs")
        state, _ = previous.binding(scene)
        identity, proof = state[3], state[5]
        cases = {}
        native = result["result"]
        check(native["exact_gate"] and not native["cost_gate"], "Prior worker scope differs")
        for stored, witness in zip(native["cases"], proof["cases"], strict=True):
            name = witness["case"]
            checkpoint_dir = archive / f"loss-{scene}.private"
            paths = {"baseline": checkpoint_dir / f"{name}-baseline.splat",
                     "fork": checkpoint_dir / f"{name}-candidate.splat"}
            expected = witness["output_signatures"]
            gold = stored["diagnostic"]["baseline_actual_loss_cotangent"]
            check(stored["case"] == name and stored["camera"] == witness["camera"] and stored["exact_gate"] and
                  stored["candidate"]["output_signatures"] == expected and stored["diagnostic"]["split_exact"] and
                  stored["candidate"]["actual_loss_cotangent"] == stored["candidate"]["isolated_loss_cotangent"] == gold and
                  previous.cost.compare_checkpoints(codec, paths, identity, expected) == witness["checkpoint_sha256"] ==
                  stored["baseline_checkpoint_sha256"] == stored["candidate"]["checkpoint_sha256"],
                  "Phase 386 archived loss checkpoint or numerical signature differs")
            cases[name] = stored["diagnostic"]
        scenes[scene] = (case_job, receipt["report_sha"], cases)
    check(set(scenes) == set(previous.cost.SCENES), "Missing Phase 386 scene")
    return scenes


def jobs():
    archived = prior_binding()
    return [dict(archived[scene][0], stage=STAGE, workload=WORKLOAD, phase386_report_sha256=REPORT_SHA,
                 phase386_worker_sha256=archived[scene][1]) for scene in previous.cost.SCENES]


def adjoint_witness(mx, image, target, golden):
    """Read back active native VJP lanes on the immutable baseline loss graph."""
    original = mx.vjp
    observed = {}

    def compare(fn, primals, cotangents):
        value, gradients = original(fn, primals, cotangents)
        name = getattr(fn, "__name__", "")
        if name in ("horizontal_conv", "vertical_conv"):
            check(name not in observed and len(primals) == len(cotangents) == len(gradients) == 1 and
                  primals[0].shape[0] == cotangents[0].shape[0] == gradients[0].shape[0] == 5,
                  "Unexpected retained full moment convolution VJP layout")
            _, (reduced,) = original(fn, [primals[0][::2]], [cotangents[0][::2]])
            expected = gradients[0][::2]
            mx.eval(expected, reduced)
            full_sig, reduced_sig = previous.signature((expected, reduced))
            observed[name] = dict(exact=full_sig == reduced_sig, full_active_signature=full_sig,
                                  reduced_signature=reduced_sig)
        return value, gradients

    with patch.object(mx, "vjp", compare):
        outputs, _ = previous.stage_probe(mx, image, target)
    check(set(observed) == {"horizontal_conv", "vertical_conv"} and previous.signature(outputs) == golden,
          "Independent staged adjoint baseline differs from actual v4")
    return dict(active_moments=list(ACTIVE_MOMENTS), exact=all(row["exact"] for row in observed.values()),
                stages=observed, scope="Independent full versus reduced native input VJPs, no timing attribution")


def execute(mx, job, directory):
    from phase291_320 import phase386_loss_candidate, phase387_loss_candidate

    check(job in jobs(), "Unexpected reduced loss-backward job")
    original_job, worker_sha, retained = prior_binding()[job["scene"]]
    cases = iter(previous.cost.CASES)

    def readback(engine, baseline, image, target, golden):
        name = next(cases)
        diary = retained[name]
        check(diary["baseline_actual_loss_cotangent"] == golden, "Fresh v4 loss differs from the Phase 386 witness")
        return dict(diary, native_profile_reused=True, source_phase=previous.STAGE, source_report_sha256=REPORT_SHA,
                    source_worker_sha256=worker_sha, intermediate_adjoint=adjoint_witness(engine, image, target, golden))

    # The frozen worker imports its factory inside execute. Change only that import target for this worker.
    with (patch.object(previous, "jobs", return_value=[original_job]),
          patch.object(previous, "diagnose", readback),
          patch.object(phase386_loss_candidate, "make_loss", phase387_loss_candidate.make_loss)):
        result = previous.execute(mx, original_job, directory)
    check(next(cases, None) is None, "Missing retained diagnostic scene/state")
    result.update(phase386_report_sha256=REPORT_SHA, phase386_worker_sha256=worker_sha,
                  diagnostic_reprofiles=0, intermediate_adjoint_equality=all(
                      row["diagnostic"]["intermediate_adjoint"]["exact"] for row in result["cases"]))
    return result
