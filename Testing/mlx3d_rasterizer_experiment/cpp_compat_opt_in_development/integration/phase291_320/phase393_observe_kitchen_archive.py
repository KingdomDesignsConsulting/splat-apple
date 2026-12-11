"""Bind the immutable Phase 392 observer to the second seeded Kitchen fixture."""

from pathlib import Path
import sys
from unittest.mock import patch

from . import phase392_observe_kitchen_archive as archive_observer


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from phase140_gpu_lease import require_inherited_lease
    from phase393_kitchen_training import bound_kitchen, fixture
    import qualification_common as qualification
    from run_phase297_replay import check

    fd = require_inherited_lease()
    descriptor, storage, spec, receipt, fixture_sha = fixture()
    archive = Path(sys.argv[2]) / "archive.json"
    write = qualification.write_report

    def report(path, value):
        if path == archive:
            check(value["phase"] == 392 and value["seed"] == spec["seed"] and
                  value["descriptor_sha256"] == receipt["descriptor_sha256"], "Second-seed archive envelope differs")
            value = dict(value, phase=393, fixture_receipt_sha256=fixture_sha)
        return write(path, value)

    with (bound_kitchen(descriptor, storage, spec, receipt), patch.object(qualification, "write_report", report)):
        archive_observer.main()
    check(require_inherited_lease() == fd, "Second seeded training lost the shared GPU lease")


if __name__ == "__main__":
    main()
