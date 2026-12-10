"""Verify the installed-wheel restart against the identical checked-out endpoint."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4]))
sys.path.insert(0, str(HERE.parent))

import audit_phase337_prepared_process_restart as restart
from audit_phase323_independent_resume import check, digest, read
from run_phase339_installed_restart import CPU, P337, STAGE, WHEEL, jobs


def audit(report, wheel):
    check(digest(wheel) == WHEEL, "Installed wheel bytes differ from CPU qualification")
    with patch.multiple(restart, STAGE=STAGE, jobs=jobs):
        result = restart.audit(report)
    prior = read(HERE / "phase337_prepared_process_restart_readback.json")
    cpu_path = HERE / "phase339_installed_cpu_receipt.json"
    cpu = read(cpu_path)
    check(digest(cpu_path) == CPU and cpu["wheel_sha256"] == WHEEL and cpu["status"] == "PASS"
          and len(cpu["source_inventory"]) == 21 and len(cpu["passed_tests"]) == 29
          and digest(HERE / "phase337_prepared_process_restart_readback.json") == P337
          and prior["status"] == "VERIFIED"
          and all(prior[key] == result[key] for key in (
              "checkpoint_sha256", "preview_frame_sha256", "preview_png_sha256", "compared_tensors",
              "exact_checkpoint", "exact_float32_rgb", "exact_png", "exact_population_edit")),
          "Installed workflow differs from the audited checkout or wheel baseline")
    raw = read(report)
    for mode, row in raw["matrix"]["rows"].items():
        check(row["wheel_sha256"] == WHEEL and row["isolated_cli"] is True and row["outside_checkout"] is True
              and row["package_files_verified"] == 21,
              f"Installed child source provenance differs: {mode}")
    result.update(phase=339, wheel_sha256=WHEEL, cpu_install_receipt_sha256=CPU,
                  checkout_restart_readback_sha256=P337, installed_cli_processes=4,
                  verified_module_files_per_process=21, isolated_working_directories=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("report", "wheel", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.report, args.wheel)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
