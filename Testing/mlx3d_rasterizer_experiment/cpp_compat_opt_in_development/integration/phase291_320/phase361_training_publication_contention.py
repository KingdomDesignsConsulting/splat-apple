"""Exercise corrected prepared-training publication with two separate CPU producers."""
import argparse
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from importlib.abc import MetaPathFinder
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from mlx_gs import prepared_train, prepared_train_streamed, preview_checkpoint
from mlx_gs.training import practical_checkpoint as codec


PHASE345 = "ec96225b2c22c04446c34bac7429471da9d67db728aea8bf5fb100fe44e531bf"
DESCRIPTOR = "ade3430d217bf05baed5ae882461cfe42f4cb2131fe4175a5dc20a3566f877af"
IDENTITY = "deterministic-sh0-keyfix-v2:" + DESCRIPTOR
MODELS = {
    1: ("1_before-edit", "fde6efe74ac6f9ec67671735589c2fdbbdc59a2352ecb8e271f96c249d1ee95e",
        "afc0972e9de06e11f31440902cc68166ad7caa33b84ccc9648f9ae124a381726"),
    2: ("0_reference", "c83e6d5a18cdbfe9365ea5da906244998a817c56a5691976dd5e9aedb81b08e8",
        "e2f74964b5248d4899c307d9a66cd6cc7dbf7cda269b83139125aa6bb8c3e5a9"),
}
SOURCE = {
    "prepared_train.py": "c18ea09f907cd3c4217b67a7753c95591e8d793c2030322587f8c3b6c27dfca5",
    "prepared_train_streamed.py": "2625fa6b61562a924286e9618aa4682bf941ff6f50c156da128fd8c441d47236",
    "preview_checkpoint.py": "e1c0d5e6e2ce62b8f9274627e771b4ee95d9c74c9d176ac5ec11c2d966b58c04",
    "training/practical_checkpoint.py": "d9c004fafbfb6eec6adc06b41e6c732d79946e035fce209531dae5d53c3d012d",
    "training/keyfix_identity.py": "7e033891176dcab142c71032be623a5da7a6263b4c2d2a57c2f39b67f5803ad0",
}
FILES = {"model.splat", "preview.json", "receipt.json"}
METRICS = ("start_step", "step", "population", "edits", "events", "view_indices", "last_loss", "training_seconds")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source_archive(report, steps):
    check(digest(report) == PHASE345, "Phase 345 report hash differs")
    label, model_sha, receipt_sha = MODELS[steps]
    private = report.with_name(report.stem + "_artifacts") / f"synthetic_spill_128x32x16_{label}.private"
    model = private / "model.splat"
    receipt = private / "receipt.json"
    check(digest(model) == model_sha and digest(receipt) == receipt_sha, "Archived checkpoint or receipt differs")
    return model, json.loads(receipt.read_bytes())


def frame(steps):
    return np.full((16, 32, 3), np.float32(steps / 4), dtype=np.float32)


def train_args(fixtures, steps, out):
    descriptor = fixtures / "spill-v3.json"
    check(digest(descriptor) == DESCRIPTOR, "Prepared descriptor differs")
    return ["--descriptor", str(descriptor), "--descriptor-sha256", DESCRIPTOR,
            "--prepared", str(fixtures / "spill-storage"), "--steps", str(steps),
            "--preview-camera", "train-0000", "--out", str(out)]


class NoMLX(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "mlx" or fullname.startswith("mlx."):
            raise ImportError("Unexpected native import during CPU contention")
        return None


def barrier(message):
    print(message, flush=True)
    if sys.stdin.buffer.read(1) != b"1":
        raise RuntimeError("Controller withheld its release")


def child(report, fixtures, steps, out, mode):
    sys.meta_path.insert(0, NoMLX())
    arguments = train_args(fixtures, steps, out)
    if mode == "late":
        return prepared_train_streamed.main(arguments)
    model, original = source_archive(report, steps)
    header, tensors = codec.load(model, IDENTITY)

    def replay(descriptor, identity, arrays, count, resume):
        check(identity == IDENTITY and count == steps and resume is None and
              descriptor["sampler_order"][:steps] == original["view_indices"], "Unexpected replay inputs")
        for view in original["view_indices"]:
            check(arrays["targets"][view].shape == (16, 32, 3), "Bad authenticated replay target")

        def save(destination):
            codec.save(destination, IDENTITY, steps, header["runtime"], tensors)

        return SimpleNamespace(save=save), {name: original[name] for name in METRICS}

    def synthetic_render(spec, params):
        check(spec["checkpoint_sha256"] == MODELS[steps][1] and all(
            params[key].tobytes() == tensors["parameter_" + key].tobytes() for key in codec.FIELDS),
            "Publisher did not render its staged checkpoint")
        return frame(steps), {"interactions": steps}

    real_mkdir = Path.mkdir

    def contend(directory, *args, **kwargs):
        if directory != out:
            return real_mkdir(directory, *args, **kwargs)
        barrier("staged")
        result = real_mkdir(directory, *args, **kwargs)
        barrier("reserved")
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(prepared_train, "train", replay))
        stack.enter_context(patch.object(preview_checkpoint, "render_frame", synthetic_render))
        if mode == "race":
            stack.enter_context(patch.object(Path, "mkdir", contend))
        return prepared_train_streamed.main(arguments)


@contextmanager
def producer(command):
    with subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as process:
        try:
            yield process
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)


def expect(process, event):
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdout, selectors.EVENT_READ)
        if not selector.select(30):
            raise TimeoutError(f"Producer did not reach {event}")
        actual = process.stdout.readline()
    check(actual == event.encode("ascii") + b"\n" and process.poll() is None,
          f"Producer failed its {event} handshake: {actual!r}")


def release(process):
    process.stdin.write(b"1")
    process.stdin.flush()


def contents(out):
    files = list(out.iterdir())
    check(all(item.name in FILES and item.is_file() and not item.is_symlink() for item in files),
          "Unexpected public file type")
    return {item.name: item.read_bytes() for item in files}


def verify(public, stdout, steps):
    check(set(public) == FILES, "Incomplete final publication")
    receipt = json.loads(public["receipt.json"])
    descriptor = json.loads(public["preview.json"])
    model_sha = sha256(public["model.splat"]).hexdigest()
    check(receipt == json.loads(stdout) and receipt["status"] == "PASS" and receipt["step"] == steps and
          receipt["identity"] == descriptor["identity"] == IDENTITY and
          receipt["checkpoint_sha256"] == descriptor["checkpoint_sha256"] == model_sha == MODELS[steps][1] and
          receipt["preview_descriptor_sha256"] == sha256(public["preview.json"]).hexdigest() and
          receipt["preview_frame_sha256"] == sha256(frame(steps).tobytes()).hexdigest(),
          "Completion marker, model or preview does not bind the selected producer")


def control(report, fixtures, out):
    worker = [sys.executable, "-E", str(Path(__file__).resolve()), "--phase345-report", str(report),
              "--fixtures", str(fixtures)]

    def command(steps, mode, location):
        return [*worker, "--child", mode, "--steps", str(steps), "--out", str(location)]

    with TemporaryDirectory(prefix="phase361-publication-") as folder:
        parent = Path(folder)
        reference = parent / "reference"
        expected = subprocess.run(command(1, "control", reference), cwd=ROOT, capture_output=True, timeout=30)
        check(expected.returncode == 0 and not expected.stderr, "Uncontested producer failed")
        reference_bytes = contents(reference)
        verify(reference_bytes, expected.stdout, 1)
        destination = parent / "contended"
        with producer(command(1, "race", destination)) as winner, producer(command(2, "race", destination)) as loser:
            expect(winner, "staged")
            expect(loser, "staged")
            check(winner.pid != loser.pid and not os.path.lexists(destination), "Both producers must stage first")
            release(winner)
            expect(winner, "reserved")
            check(contents(destination) == {}, "Winner did not pause before writing public files")
            release(loser)
            stdout, stderr = loser.communicate(timeout=30)
            check(loser.returncode == 1 and not stdout and b"File exists" in stderr and contents(destination) == {},
                  "Losing producer changed the winner's empty reservation")
            release(winner)
            stdout, stderr = winner.communicate(timeout=30)
            check(winner.returncode == 0 and not stderr, "Winning producer failed")
        actual = contents(destination)
        verify(actual, stdout, 1)
        check(actual == reference_bytes, "Contended winner differs from uncontested control")
        late = subprocess.run(command(2, "late", destination), cwd=ROOT, capture_output=True, timeout=30)
        check(late.returncode == 1 and not late.stdout and b"Output path already exists" in late.stderr and
              contents(destination) == actual, "Late retry changed the committed winner")
        new_path = parent / "fresh"
        fresh = subprocess.run(command(2, "control", new_path), cwd=ROOT, capture_output=True, timeout=30)
        check(fresh.returncode == 0 and not fresh.stderr, "Fresh-path retry failed")
        alternative = contents(new_path)
        verify(alternative, fresh.stdout, 2)
        check(actual["model.splat"] != alternative["model.splat"] and contents(destination) == actual,
              "Independent retry did not preserve the exact original winner")
    for steps in MODELS:
        source_archive(report, steps)
    result = dict(phase=361, status="VERIFIED", scope="two simultaneous CPU publishers with archived native numerics",
                  phase345_report_sha256=PHASE345, descriptor_sha256=DESCRIPTOR, source_sha256=SOURCE,
                  harness_sha256=digest(Path(__file__)), gpu_invocations=0, distinct_race_processes=2,
                  both_staged_before_reservation=True, winner_marker_absent_until_publication=True,
                  loser_exit=loser.returncode, winner_exit=winner.returncode, late_same_path_exit=late.returncode,
                  fresh_destination_exit=fresh.returncode, winner_matches_uncontested_bytes=True,
                  winner_sha256={name: sha256(data).hexdigest() for name, data in actual.items()},
                  fresh_sha256={name: sha256(data).hexdigest() for name, data in alternative.items()})
    with out.open("x") as file:
        json.dump(result, file, indent=2, sort_keys=True)
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase345-report", required=True, type=Path)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--child", choices=("control", "race", "late"))
    parser.add_argument("--steps", type=int, choices=tuple(MODELS))
    args = parser.parse_args()
    check(all(digest(ROOT / "mlx_gs" / name) == expected for name, expected in SOURCE.items()),
          "Publication source differs from the selected tree")
    if args.child:
        if args.steps is None:
            parser.error("--child requires --steps")
        sys.exit(child(args.phase345_report.resolve(strict=True), args.fixtures.resolve(strict=True),
                       args.steps, args.out.absolute(), args.child))
    control(args.phase345_report.resolve(strict=True), args.fixtures.resolve(strict=True), args.out)
