"""Verify the reordered preview publication against the frozen baseline."""
import argparse
import errno
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import phase356_preview_publication_faults as probe


PREVIEW_SHA = "e1c0d5e6e2ce62b8f9274627e771b4ee95d9c74c9d176ac5ec11c2d966b58c04"
BASELINE_SHA = "7ea1067611e14998cceadc4ebc1e6fb3b41ec20a78eb946dbdb1e698e6cbf763"
FINAL = "output-final-fsync"


def child(source, out, edge):
    original_fsync = os.fsync

    def fail_final(fd):
        info = os.fstat(fd)
        if (edge == FINAL and stat.S_ISDIR(info.st_mode) and os.path.samestat(info, out.stat())
                and (out / probe.MARKER).is_file()):
            raise OSError(errno.EIO, f"Injected {FINAL}")
        return original_fsync(fd)

    with patch.object(os, "fsync", fail_final):
        return probe.child(source, out, edge)


def verify(source, out):
    baseline_path = Path(__file__).with_name("phase356_cpu_preview_publication_readback.json")
    probe.check(probe.digest(baseline_path) == BASELINE_SHA, "Frozen baseline receipt differs")
    baseline = json.loads(baseline_path.read_bytes())
    probe.check(probe.digest(source / "model.splat") == probe.MODEL and
                probe.digest(source / "preview.json") == probe.DESCRIPTOR, "Input artifacts differ")
    control = baseline["cases"][0]
    cases = {**probe.CASES, FINAL: (1, [probe.PNG])}
    for edge in ("output-directory-fsync", "parent-directory-fsync"):
        cases[edge] = (1, [probe.PNG])
    check = probe.check
    rows = []
    with TemporaryDirectory(prefix="phase356-verify-") as temp:
        for edge, (code, names) in cases.items():
            host = Path(temp) / edge
            host.mkdir()
            destination = host / "public"
            cmd = [sys.executable, "-E", str(Path(__file__).resolve()),
                   "--source", str(source), "--out", str(destination), "--child", edge]
            if code == -signal.SIGKILL:
                probe.kill_at(cmd, edge, cwd=probe.ROOT)
            else:
                result = subprocess.run(cmd, cwd=probe.ROOT, capture_output=True, timeout=45)
                check(result.returncode == code and bool(result.stdout) == (code == 0), f"CLI exit differs at {edge}")
                if code == 1:
                    check(f"Injected {edge}".encode() in result.stderr, f"Expected I/O error at {edge}")
            actual = probe.snapshot(destination)
            expected = None if names is None else {key: control["public_sha256"][key] for key in names}
            check(actual == expected, f"Public state or bytes differ at {edge}")
            decoded = None if names is None else probe.validate_png(destination)
            check(decoded is None or decoded == control["decoded_rgb_sha256"], f"Decoded RGB differs at {edge}")
            if edge == "control":
                check(json.loads(result.stdout) == json.loads((destination / probe.MARKER).read_bytes()),
                      "Successful CLI and on-disk receipt differ")
            rows.append(dict(edge=edge, exit_code=code, public_files=names, public_sha256=actual,
                             decoded_rgb_sha256=decoded))
    check(probe.digest(source / "model.splat") == probe.MODEL and
          probe.digest(source / "preview.json") == probe.DESCRIPTOR, "Input artifacts were altered")
    report = dict(phase=356, status="VERIFIED", preview_source_sha256=PREVIEW_SHA,
                  baseline_sha256=BASELINE_SHA, controller_sha256=probe.digest(Path(__file__)),
                  probe_sha256=probe.digest(Path(probe.__file__)), source_checkpoint_sha256=probe.MODEL,
                  input_descriptor_sha256=probe.DESCRIPTOR, native_render_invocations=0, cases=rows)
    with out.open("x") as file:
        json.dump(report, file, indent=2, sort_keys=True)
        file.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--child")
    args = cli.parse_args()
    probe.check(probe.digest(Path(probe.preview.__file__)) == PREVIEW_SHA, "Candidate preview differs")
    source, out = args.source.resolve(strict=True), args.out.absolute()
    if args.child:
        sys.exit(child(source, out, args.child))
    verify(source, out)
