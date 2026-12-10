"""Measure CPU preview completion-marker visibility across process death and I/O errors."""
import argparse
import contextlib
import errno
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from phase348_publication_faults import digest, kill_at, stop_at

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

from mlx_gs import preview_checkpoint as preview


SOURCE_PIN = "dc782aa3c306fba060597f50475649914d3eea61ccdce2ff6712ba87a0996c32"
MODEL = "c83e6d5a18cdbfe9365ea5da906244998a817c56a5691976dd5e9aedb81b08e8"
DESCRIPTOR = "c6013103a609bfb892d70d0ed1ec7d43fab4d33d6a2dcd76f8d89fdb6f43cfac"
PNG = "preview.png"
MARKER = "receipt.json"
CASES = {
    "control": (0, [PNG, MARKER]),
    "before-marker": (-9, [PNG]),
    "after-marker": (-9, [PNG, MARKER]),
    "png-file-fsync": (1, None),
    "receipt-file-fsync": (1, None),
    "output-directory-fsync": (1, [PNG, MARKER]),
    "parent-directory-fsync": (1, [PNG, MARKER]),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sample_frame():
    """A CPU frame spanning clip bounds, with distinct channel bytes."""
    value = np.arange(32 * 16 * 3, dtype=np.float32).reshape(16, 32, 3)
    return ((value % 257) - 15) / np.float32(240)


def preview_args(source, out):
    return ["--descriptor", str(source / "preview.json"), "--descriptor-sha256", DESCRIPTOR,
            "--checkpoint", str(source / "model.splat"), "--out", str(out)]


def install(stack, edge, out):
    real_link, real_sync = os.link, os.fsync
    file_syncs = []

    def link(source, target, *args, **kwargs):
        if Path(target) != out / MARKER:
            return real_link(source, target, *args, **kwargs)
        stop_at("before-marker", edge)
        result = real_link(source, target, *args, **kwargs)
        stop_at("after-marker", edge)
        return result

    def sync(fd):
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode):
            # Directory identity is checked by the already-open descriptor.
            identity = (info.st_dev, info.st_ino)
            targets = {}
            for key, target in (("output-directory-fsync", out), ("parent-directory-fsync", out.parent)):
                target_info = target.stat()
                targets[(target_info.st_dev, target_info.st_ino)] = key
            operation = targets.get(identity)
        else:
            file_syncs.append((info.st_dev, info.st_ino))
            check(stat.S_ISREG(info.st_mode) and len(file_syncs) <= 2, "Unexpected preview file fsync")
            operation = ("png-file-fsync", "receipt-file-fsync")[len(file_syncs) - 1]
        if operation == edge:
            raise OSError(errno.EIO, f"Injected {edge}")
        return real_sync(fd)

    stack.enter_context(patch.object(os, "link", link))
    stack.enter_context(patch.object(os, "fsync", sync))
    stack.enter_context(patch.object(preview, "render_frame",
                                     return_value=(sample_frame(), {"source": "cpu publication fixture"})))


def child(source, out, edge):
    with contextlib.ExitStack() as stack:
        install(stack, edge, out)
        result = preview.main(preview_args(source, out))
        check("mlx.core" not in sys.modules, "Publisher probe unexpectedly loaded MLX")
        return result


def snapshot(out):
    if not os.path.lexists(out):
        return None
    check(out.is_dir() and not out.is_symlink(), "Expected a regular publication directory")
    members = list(out.iterdir())
    check(all(p.is_file() and not p.is_symlink() and p.name in (PNG, MARKER) for p in members),
          "Unexpected public preview artifacts")
    return {p.name: digest(p) for p in members}


def validate_png(out):
    expected = (np.clip(sample_frame(), 0, 1) * np.float32(255)).astype(np.uint8).tobytes()
    with Image.open(out / PNG) as image:
        observed = image.tobytes()
        check(image.mode == "RGB" and image.size == (32, 16) and observed == expected,
              "Published PNG differs from the expected CPU fixture")
    return sha256(observed).hexdigest()


def controller(source, out):
    check(digest(source / "model.splat") == MODEL and digest(source / "preview.json") == DESCRIPTOR,
          "Source preview or checkpoint differs")
    reports = []
    expected = None
    with TemporaryDirectory(prefix="phase356-preview-publication-") as temp:
        home = Path(temp)
        for edge, (expected_code, names) in CASES.items():
            directory = home / edge
            directory.mkdir()
            destination = directory / "publication"
            command = [sys.executable, "-E", str(Path(__file__).resolve()),
                       "--source", str(source), "--out", str(destination), "--child", edge]
            if expected_code == -9:
                kill_at(command, edge, cwd=ROOT)
                exit_code, success_line = -9, False
            else:
                result = subprocess.run(command, cwd=ROOT, capture_output=True, timeout=45)
                exit_code, success_line = result.returncode, bool(result.stdout)
                check(exit_code == expected_code and success_line == (edge == "control"),
                      f"Unexpected CLI status at {edge}")
                if edge != "control":
                    check(f"Injected {edge}".encode() in result.stderr, f"Expected injected I/O error at {edge}")
            observed = snapshot(destination)
            check((observed is None and names is None) or
                  (observed is not None and names is not None and set(observed) == set(names)),
                  f"Unexpected public members after {edge}")
            decoded = validate_png(destination) if observed is not None and PNG in observed else None
            if observed is not None and MARKER in observed:
                receipt = json.loads((destination / MARKER).read_bytes())
                check(receipt["png_sha256"] == observed[PNG] and receipt["checkpoint_sha256"] == MODEL
                      and receipt["descriptor_sha256"] == DESCRIPTOR and receipt["status"] == "PASS",
                      f"Receipt provenance differs at {edge}")
                if edge == "control":
                    expected = observed
                    check(json.loads(result.stdout) == receipt, "Successful CLI receipt differs from disk")
            if observed is not None:
                check(all(expected[k] == v for k, v in observed.items()), f"Public bytes differ at {edge}")
                retry = subprocess.run([sys.executable, "-E", "-m", "mlx_gs.preview_checkpoint",
                                        *preview_args(source, destination)], cwd=ROOT, capture_output=True, timeout=30)
                check(retry.returncode == 1 and not retry.stdout and b"Output path already exists" in retry.stderr
                      and snapshot(destination) == observed, "Existing preview was overwritten by retry")
            reports.append(dict(edge=edge, exit_code=exit_code, cli_reported_success=success_line,
                                public_files=names, public_sha256=observed, decoded_rgb_sha256=decoded))
    check(digest(source / "model.splat") == MODEL and digest(source / "preview.json") == DESCRIPTOR,
          "Source artifacts changed")
    value = dict(phase=356, status="VERIFIED", scope="CPU real preview publication with deterministic synthetic RGB",
                 source_sha256=SOURCE_PIN, harness_sha256=digest(Path(__file__)), input_checkpoint_sha256=MODEL,
                 input_descriptor_sha256=DESCRIPTOR, native_render_invocations=0, cases=reports)
    with out.open("x") as file:
        json.dump(value, file, indent=2, sort_keys=True)
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--child", choices=CASES)
    args = parser.parse_args()
    check(digest(Path(preview.__file__)) == SOURCE_PIN, "Frozen preview source differs")
    source, out = args.source.resolve(strict=True), args.out.absolute()
    if args.child:
        sys.exit(child(source, out, args.child))
    controller(source, out)
