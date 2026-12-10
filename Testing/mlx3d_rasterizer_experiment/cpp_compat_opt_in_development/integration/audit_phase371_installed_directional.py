"""Qualify the directional wheel and reject cross-identity restores on CPU."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import audit_phase344_installed_workflow as prior
import audit_phase352_installed_corrected as phase352
import audit_phase359_installed_workflow as earlier
from audit_phase339_installed_workflow import require, run
import build_phase344_streamed_wheel as baseline
import build_phase371_directional_wheel as package
from qualification_common import ROOT, digest, write_report

DOC = prior.DOC
RESULTS = ROOT / "results/phase291-320"
P369 = RESULTS / "phase369-directional-restart-20261209-174604"
STAGE = RESULTS / "phase369-fresh-directional-kitchen-20261209-173744"
FIXTURE_PROOF = DOC / "phase369_directional_fixture_readback.json"
TRAIN = "mlx_gs.prepared_train_streamed"
LEGACY = "mlx_gs.prepared_train"
RENDER = "mlx_gs.preview_checkpoint"
PACK = earlier.PACK
EXPORT = earlier.EXPORT
BACKEND = "deterministic-sh0-directional-mean-v3"
PREVIEW_RENDERER = "bounded-sh0-keyfix-v2"
CPU_FORBIDDEN = {"training/deterministic_shape_directional.py", "training/directional_mean.py",
                 "training/deterministic_shape_keyfix.py", "renderer/projected_metal.py"}
TRAIN_CPU = ("prepared_train_streamed.py", "prepared_train.py", "preview_checkpoint.py",
             "training/directional_identity.py", "training/practical_checkpoint.py")
PREVIEW_CPU = ("preview_checkpoint.py", "training/directional_identity.py", "training/practical_checkpoint.py")


def reference():
    """Authenticate the Stage 369 retained source, directional activation and all outputs."""
    profile = package.profile()
    provide = P369.with_suffix(".json")
    require(digest(provide) == profile["phase369_report_sha256"] and
            digest(FIXTURE_PROOF) == profile["fixture_readback_sha256"], "Phase 369 evidence hashes differ")
    report = prior.read(provide)
    fixture = prior.read(FIXTURE_PROOF)
    require(report["status"] == fixture["status"] == "PASS" and report["matrix"]["exact_recovery"] is True and
            report["matrix"]["source_fixture_report_sha256"] == profile["fixture_readback_sha256"] and
            fixture["backend"] == BACKEND and fixture["descriptor_version"] == 4 and
            fixture["size"] == [640, 480] and fixture["identity"] == BACKEND + ":" + fixture["descriptor_sha256"],
            "Unqualified Phase 369 source")
    parent = P369.with_name(P369.name + "_artifacts")
    outputs = {}
    names = {e["name"]: e["result"]["result"] for e in report["workers"]}
    for role, pins in profile["artifacts"].items():
        folder = parent / (pins["name"] + ".private")
        receipt = folder / "receipt.json"
        require(digest(receipt) == pins["receipt"] == names[pins["name"]]["receipt_sha256"],
                "Archived Phase 369 receipt differs")
        paths = dict(receipt=receipt)
        if role == "preview":
            paths["png"] = folder / "preview.png"
            require(digest(paths["png"]) == pins["png"], "Archived Phase 369 PNG differs")
        else:
            paths.update(model=folder / "model.splat", preview=folder / "preview.json")
            require(digest(paths["model"]) == pins["model"] == names[pins["name"]]["checkpoint_sha256"] and
                    digest(paths["preview"]) == pins["preview"], "Archived Phase 369 model or descriptor differs")
        if role == "active-proof":
            paths["active"] = parent / (pins["name"] + ".active-proof.json")
            require(digest(paths["active"]) == pins["active"] == names[pins["name"]]["active_evidence_sha256"],
                    "Archived Phase 369 activation proof differs")
            active = prior.read(paths["active"])
            require(active["selected_rows"] == [713] and active["selected_interactions"] == 1 and
                    active["selected_gradient_changed_vs_v3"] and active["candidate_rejected_by_v3"] and
                    active["ordinary_native_selected_rows"] == active["ordinary_directional_worklist_calls"] == 0,
                    "Phase 369 activation, identity or ordinary witness differs")
        outputs[role] = paths
    require(outputs["reference"]["model"].read_bytes() == outputs["resumed"]["model"].read_bytes(),
            "Archived Phase 369 direct and restored bytes differ")
    return fixture, outputs


def prepared(root, fixture, *, packed_receipt):
    descriptor = root / "descriptor.json"
    storage = root / "prepared"
    manifest = storage / "manifest.json"
    spec = prior.read(descriptor)
    require(digest(descriptor) == fixture["descriptor_sha256"] and digest(manifest) == fixture["prepared_sha256"] and
            digest(storage / "geometry.npz") == fixture["geometry_sha256"] and
            digest(storage / "target-index.bin") == fixture["target_index_sha256"] and
            digest(root / "receipt.json") == packed_receipt and spec["backend"] == BACKEND and spec["version"] == 4 and
            spec["views"] == [{"id": "train-0049", "role": "train"}, {"id": "train-0000", "role": "train"}] and
            spec["sampler_order"] == [0, 1], "Directional prepared storage or exposure differs")
    index = (storage / "target-index.bin").read_bytes()
    earlier.archive_inventory(storage, spec, index)
    return descriptor, storage


@contextmanager
def installed(wheel):
    with patch.object(earlier, "package", package), earlier.installed(wheel) as ready:
        yield ready


def literal(work, module, args, label, required, expected_error=None):
    origin = work / (label + ".origin.json")
    command = [work / "venv/bin/python", "-I", "-m", module, *args]
    process = run(command, work / "consumer", prior.origin_env(origin), expected=0 if expected_error is None else 1)
    with patch.object(earlier, "package", package):
        trace = earlier.provenance(origin, module, required)
    require(not CPU_FORBIDDEN.intersection(trace["project_files"]) and not list((work / "consumer").iterdir()),
            "CPU command imported a native implementation or wrote to its consumer directory")
    if expected_error is not None:
        require(expected_error in process.stderr and not process.stdout, "Different CPU rejection: " + label)
        return dict(rejected=True, expected_error=expected_error, origin=trace)
    data = json.loads(process.stdout)
    require(data["status"] == "PASS", "Expected success from " + module)
    return dict(receipt=data, origin=trace)


def version_inputs(fixture, outputs, packed):
    old = baseline.profile()["streamed"]
    old_root = ROOT / old["previous_dir"]
    v3, v3_files = phase352.fixture("kitchen")
    v1 = prior.v1audit.PINS
    values = {
        1: dict(module=LEGACY, descriptor=prior.PREPARED/"descriptor.json", digest=v1["descriptor.json"],
                storage=prior.PREPARED/"prepared.npz", model=prior.RESUMED/"model.splat", sha=v1["model.splat"],
                step=121, views=255, identity=v1["descriptor.json"]),
        2: dict(module=TRAIN, descriptor=prior.STREAM/"descriptor.json", digest=old["descriptor_sha256"],
                storage=prior.STREAM/"prepared", model=old_root/old["before_path"]/"model.splat", sha=old["resume_sha256"],
                step=119, views=255, identity=old["descriptor_sha256"]),
        3: dict(module=TRAIN, descriptor=v3_files["descriptor"], digest=v3["descriptor"], storage=v3_files["storage"],
                model=v3_files["before"], sha=v3["before"], step=119, views=255,
                identity=phase352.BACKEND + ":" + v3["descriptor"]),
        4: dict(module=TRAIN, descriptor=packed/"descriptor.json", digest=fixture["descriptor_sha256"],
                storage=packed/"prepared", model=outputs["before-edit"]["model"],
                sha=package.profile()["artifacts"]["before-edit"]["model"], step=119, views=2, identity=fixture["identity"]),
    }
    require(all(digest(p["descriptor"]) == p["digest"] and digest(p["model"]) == p["sha"] for p in values.values()),
            "Legacy compatibility reference changed")
    return values


def restore_args(spec, model):
    return ["--descriptor", spec["descriptor"], "--descriptor-sha256", spec["digest"], "--prepared", spec["storage"],
            "--resume", model["model"], "--resume-sha256", model["sha"], "--validate-only"]


def legacy_compatibility(work, values):
    positives, mismatches = {}, {}
    for v, spec in values.items():
        result = literal(work, spec["module"], restore_args(spec, spec), f"v{v}-restore",
                         TRAIN_CPU if v > 1 else TRAIN_CPU[1:])
        receipt = result["receipt"]
        require(receipt["version"] == v and receipt["identity"] == spec["identity"] and
                receipt["training_views"] == spec["views"] and receipt["start_step"] == spec["step"] and
                receipt.get("training_descriptor_sha256") == (spec["digest"] if v >= 3 else None),
                "Installed v1–v4 positive identity or compatibility fields differ")
        positives[str(v)] = result
    for old in (1, 2, 3):
        for desc, model in ((4, old), (old, 4)):
            spec = values[desc]
            label = f"v{desc}-descriptor-v{model}-checkpoint"
            mismatches[label] = literal(work, spec["module"], restore_args(spec, values[model]), label,
                                        TRAIN_CPU if desc > 1 else TRAIN_CPU[1:], "Checkpoint identity")
    return positives, mismatches


def pack(work, private, fixture):
    proof = prior.read(FIXTURE_PROOF)
    manifest = STAGE / "source.json"
    packed = private / "packed"
    args = ["--source-dir", STAGE/"source", "--source-manifest", manifest, "--source-manifest-sha256",
            proof["source_manifest_sha256"]]
    require(digest(manifest) == proof["source_manifest_sha256"], "Phase 369 source manifest changed")
    explicit = literal(work, PACK, [*args, "--backend", BACKEND, "--out", packed], "v4-pack",
                       ("pack_prepared_streamed.py", *TRAIN_CPU))
    default = private / "default-pack"
    normal = literal(work, PACK, [*args, "--out", default], "v2-default-pack", ("pack_prepared_streamed.py", *TRAIN_CPU))
    actual, prior_store = prepared(packed, fixture, packed_receipt=fixture["pack_receipt_sha256"])
    spec = prior.read(actual)
    ordinary = prior.read(default/"descriptor.json")
    default_receipt = normal["receipt"]
    require(explicit["receipt"] == prior.read(packed / "receipt.json") and
            ordinary == dict(spec, version=2, backend="deterministic-sh0-v1") and
            default_receipt == prior.read(default/"receipt.json") and default_receipt["descriptor_version"] == 2 and
            default_receipt["checkpoint_identity"] == digest(default/"descriptor.json") and
            default_receipt["prepared_sha256"] == fixture["prepared_sha256"] and
            all((default/"prepared"/f.name).read_bytes() == f.read_bytes() for f in prior_store.iterdir()),
            "Default v2 store or explicit v4 publication differs")
    return packed, dict(explicit=explicit, default=normal, exact_storage_for_both=True,
                        receipt_sha256=digest(packed/"receipt.json"))


def negative_training(work, spec):
    original = prior.read(spec["descriptor"])
    reserialized = work / "directional-other-digest.json"
    reserialized.write_text(json.dumps(original, sort_keys=True, indent=2) + "\n")
    sha = digest(reserialized)
    require(sha != spec["digest"], "Other serialization did not change descriptor identity")
    wrong_v4 = work / "directional-wrong-version.json"
    wrong_v4.write_text(json.dumps(dict(original, version=3)) + "\n")
    missing = "0" * 64
    cases = [
        ("same-semantics-different-exact-digest", dict(spec, descriptor=reserialized, digest=sha), spec,
         "Checkpoint identity"),
        ("wrong-directional-version", dict(spec, descriptor=wrong_v4, digest=digest(wrong_v4)), spec,
         "Unsupported training descriptor version or backend"),
        ("wrong-directional-descriptor-hash", dict(spec, digest=missing), spec, "SHA-256 mismatch"),
        ("wrong-directional-model-hash", spec, dict(spec, sha=missing), "SHA-256 mismatch"),
    ]
    return {key: literal(work, TRAIN, restore_args(desc, model), key, TRAIN_CPU, error)
            for key, desc, model, error in cases}


def cross_preview_export(work, private, v3, outputs):
    corrected_model = phase352.fixture("kitchen")[1]["endpoint"]
    corrected_preview = phase352.fixture("kitchen")[1]["preview_descriptor"]
    checkpoint = outputs["resumed"]["model"]
    preview = outputs["resumed"]["preview"]
    old, new = prior.read(corrected_preview), prior.read(preview)
    require(old["identity"].startswith(phase352.BACKEND + ":") and new["identity"].startswith(BACKEND + ":") and
            old["version"] == new["version"] == 2 and old["renderer"] == new["renderer"] == PREVIEW_RENDERER and
            v3["identity"] == old["identity"], "Different corrected preview sources")
    result = {}
    for label, envelope, model, reason in (
        ("legacy-renderer-downgrade", dict(new, version=1, renderer="bounded-sh0-v1"), checkpoint,
         "requires its corrected preview renderer"),
        ("v3-identity-v4-model", dict(new, identity=old["identity"]), checkpoint, "Checkpoint identity"),
        ("v4-identity-v3-model", dict(old, identity=new["identity"]), corrected_model, "Checkpoint identity"),
        ("malformed-directional-identity", dict(new, identity=BACKEND + ":no"), checkpoint,
         "Wrong checkpoint identity for the directional mean trainer"),
    ):
        descriptor = work / (label + ".json")
        descriptor.write_text(json.dumps(envelope) + "\n")
        args = ["--descriptor", descriptor, "--descriptor-sha256", digest(descriptor), "--checkpoint", model]
        out = private / ("rejected-" + label)
        validation = literal(work, RENDER, [*args, "--validate-only"], label + "-preview", PREVIEW_CPU, reason)
        export = literal(work, EXPORT, [*args, "--out", out], label + "-export",
                         ("export_checkpoint_ply.py", *PREVIEW_CPU), reason)
        require(not out.exists(), "Rejected PLY publication created output")
        result[label] = dict(preview=validation, export=export)
    positive = literal(work, RENDER, ["--descriptor", preview, "--descriptor-sha256", digest(preview),
                                      "--checkpoint", checkpoint, "--validate-only"], "v4-corrected-preview", PREVIEW_CPU)
    require(positive["receipt"]["identity"] == new["identity"] and positive["receipt"]["step"] == 121 and
            positive["receipt"]["renderer"] == PREVIEW_RENDERER, "Directional preview CPU binding differs")
    with patch.object(earlier, "package", package):
        export = earlier.verify_export(work, private / "ply", preview, checkpoint, "v4-corrected-ply")
    return dict(positive_preview=positive, valid_export=export, rejected=result)


def audit(private):
    private.mkdir(parents=True, exist_ok=False)
    fixture, outputs = reference()
    wheel = package.build(private)
    with TemporaryDirectory(prefix="splat371-rebuild-") as tmp:
        require(package.build(Path(tmp)).read_bytes() == wheel.read_bytes(), "Independent v4 wheels differ")
    with installed(wheel) as (work, inventory):
        prior.exercise_observer(work)
        with patch.object(phase352, "package", package), patch.object(earlier, "package", package):
            targets = phase352.resolver_controls(work, wheel)
            dependencies = earlier.verify_dependencies(work, wheel)
            passed = phase352.test_suite(work, package.profile())
        packed, packing = pack(work, private, fixture)
        inputs = version_inputs(fixture, outputs, packed)
        positives, cross = legacy_compatibility(work, inputs)
        negative = negative_training(work, inputs[4])
        outputs_cpu = cross_preview_export(work, private, inputs[3], outputs)
    spec = package.profile()
    return dict(phase=371, status="PASS", github_commit=spec["github_commit"], source_tree=spec["source_tree"],
                source_inventory=inventory["files"], wheel_name=wheel.name, wheel_sha256=digest(wheel),
                builds=2, installed_distributions=inventory["distributions"], offline_resolved_wheels=dependencies,
                platform_targets=targets, probe_sha256=digest(prior.PROBE), passed_tests=passed,
                positive_restore=positives, cross_identity_restore=cross, other_training_refusals=negative,
                packing=packing, preview_export=outputs_cpu, phase369_report_sha256=spec["phase369_report_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    report = audit(args.private_dir.resolve())
    write_report(args.out, report)
    print("PASS", report["wheel_sha256"], len(report["passed_tests"]), "installed CPU tests")
