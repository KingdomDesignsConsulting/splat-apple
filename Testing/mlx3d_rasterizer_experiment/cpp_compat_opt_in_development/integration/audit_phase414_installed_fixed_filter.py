"""Rebuild the private fixed-filter wheel and exercise four installed CPU routes."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import audit_phase404_installed_subgroup_tiles as prior
import build_phase414_fixed_filter_wheel as package
from qualification_common import digest, write_report

INSPECT = """
from contextlib import redirect_stderr
from hashlib import sha256
from importlib.resources import files
from io import StringIO
import json
import sys
from unittest.mock import patch

from mlx_gs import prepared_train_fixed_filter as entry
from mlx_gs.training import subgroup_tiles_experimental as tiles

payload = entry.verified_filter()
raw = files("mlx_gs.training").joinpath("fixed_filter_experimental.py").read_bytes()
marker = bytes([34])*3 + b'Experiment with a three-lane backward'
derived = raw[raw.index(marker):]
assert payload.make_loss.__globals__["fixed"] is payload.fixed
assert payload.fixed.__globals__["apply_axis"] is payload.apply_axis
assert payload.kernel.__wrapped__.__globals__["shader"] is payload.shader
assert not any(k == "mlx" or k.startswith("mlx.") for k in sys.modules)

def refusal(module, member, message, args):
    diagnostic = StringIO()
    with patch.object(module, member, getattr(module, member) + " "), redirect_stderr(diagnostic):
        assert entry.main(args) == 1
    assert message in diagnostic.getvalue()

refusal(payload, "SOURCE", "fixed filter shader differs", ["--validate-only"])
refusal(tiles, "TILE_SOURCE", "shader or Metal header differs", sys.argv[1:])
refusal(tiles, "HEADER", "shader or Metal header differs", sys.argv[1:])
assert not any(k == "mlx" or k.startswith("mlx.") for k in sys.modules)
print(json.dumps(dict(status="PASS", altered_filter_rejected=True, altered_tile_rejected=True,
    altered_header_rejected=True, native_imports=0, installed_kernel_wiring_verified=True,
    payload_sha256=sha256(raw).hexdigest(), derived_sha256=sha256(derived).hexdigest(), shaders=entry.SHADERS)))
"""


def audit(wheel, results):
    gate = package.eligibility()
    baseline = package.base_wheel_path()
    with TemporaryDirectory(prefix="splat414-rebuild-") as directory:
        rebuilt = package.build(directory)
        package.require(wheel.name == rebuilt.name and wheel.read_bytes() == rebuilt.read_bytes(),
                        "Independent fixed filter wheel rebuild differs")
    descriptor = results / prior.DESCRIPTOR
    store = results / prior.STORE_DIR
    prefix = results / prior.PHASE376 / prior.PREFIX
    package.require(digest(descriptor) == prior.V4 and digest(store / "manifest.json") == prior.STORE
                    and digest(prefix) == prior.P376_PREFIX_SHA, "Frozen Kitchen CPU inputs differ")
    args = ["--descriptor", descriptor, "--descriptor-sha256", prior.V4,
            "--prepared", store, "--resume", prefix, "--resume-sha256", prior.P376_PREFIX_SHA]
    installer = prior.installer
    same = {}
    with patch.object(installer, "package", package), installer.installed(wheel) as (work, inventory):
        installer.prior.exercise_observer(work)
        required = ("prepared_train_streamed.py", "prepared_train.py", "preview_checkpoint.py",
                    "training/practical_checkpoint.py")
        additions = (("prepared_train_compact_loss.py",), (package.base.ENTRY_PATH, package.base.SHADER_PATH),
                     (package.ENTRY_PATH, package.SHADER_PATH))
        for i, mod in enumerate((prior.STOCK, prior.COMPACT, package.base.ENTRY, package.ENTRY)):
            label = mod.split(".")[-1]
            item = prior.invoke(work, ["-m", mod], [*args, "--validate-only"], label,
                                required + sum(additions[:i], ()))
            package.require(not set(sum(additions[i:], ())).intersection(item["origin"]["project_files"]),
                            "Validation imported a later experimental entry")
            same[label] = item
        first = same["prepared_train_streamed"]["receipt"]
        package.require(all(value["receipt"] == first for value in same.values()) and
                        first["status"] == "PASS" and first["mode"] == "validation" and
                        first["version"] == 4 and first["start_step"] == 119 and
                        first["target_validation"] == "all_views" and first["training_views"] == 255,
                        "Stock, compact, subgroup and fixed CPU receipts differ")
        wrong = list(args)
        wrong[3] = "0" * 64
        launch = ["-m", package.ENTRY]
        invalid = prior.invoke(work, launch, [*wrong, "--validate-only"], "wrong-descriptor",
                               (package.ENTRY_PATH,), "SHA-256 mismatch")
        bad_size = work / "unsupported.json"
        bad_size.write_text(json.dumps(dict(json.loads(descriptor.read_bytes()), size=[383, 256])))
        unsupported = prior.invoke(work, launch, ["--descriptor", bad_size, "--descriptor-sha256",
                                   digest(bad_size), "--validate-only"], "unsupported-size",
                                   (package.ENTRY_PATH,), "Fixed filter requires 640x480 or 384x256")
        dry_output = work / "forbidden-native-output"
        missing = prior.invoke(work, launch, [*args, "--steps", "1", "--out", dry_output], "missing-lease",
                               (package.ENTRY_PATH,), "requires its admitting parent and inherited GPU lease")
        package.require(not dry_output.exists(), "Missing-lease refusal published an output")
        shader = prior.invoke(work, ["-c", INSPECT], [*args, "--validate-only"], "shader-readback",
                              (package.ENTRY_PATH, package.SHADER_PATH, package.base.ENTRY_PATH, package.base.SHADER_PATH))
        proof = gate["filter_proof"]
        package.require(shader["receipt"] == dict(status="PASS", altered_filter_rejected=True,
                        altered_tile_rejected=True, altered_header_rejected=True, native_imports=0,
                        installed_kernel_wiring_verified=True, payload_sha256=package.GENERATED_PAYLOAD_SHA256,
                        derived_sha256=proof["derived_sha256"], shaders=proof["shaders"]),
                        "Installed fixed filter wiring or negative readback differs")
    package.require(digest(baseline) == package.BASE_SHA256, "Private Phase 404 wheel changed")
    return dict(phase=414, status="PASS", scope="isolated CPU wheel validation", wheel_sha256=digest(wheel),
                reproducible_builds=2, inherited_modules=34, qualification=gate, verified_inventory=inventory,
                base_wheel_sha256=package.BASE_SHA256, base_wheel_unchanged=True, validations=same,
                wrong_descriptor=invalid, unsupported_size=unsupported, missing_lease=missing, installed_shader=shader,
                native_execution=False, source_image_reads=0, dev_reads=0, final_reads=0)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wheel", type=Path, required=True)
    cli.add_argument("--results-root", type=Path, default=package.RESULTS)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    package.require(not args.out.exists() and not args.out.is_symlink(), "Require a fresh private report")
    write_report(args.out, audit(args.wheel.resolve(strict=True), args.results_root.resolve(strict=True)))


if __name__ == "__main__":
    main()
