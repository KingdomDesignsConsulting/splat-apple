"""Bounded CPU process-death qualification of the prepared training publisher."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))

import numpy as np

from mlx_gs import prepared_train as prepared

IDENTITY = "17d787e096cc12d2988a7e3d5a1dba203559e93381b6f8821ae431bb188a4e4a"
CHECKPOINT = "db5bc94d9e6b830ec9907de5ac59644564402495c8978d1bc286e4f67609c858"
PREVIEW = "402f51578260467370b12428ab6cac848f70e38ccfcbbfd20152e4b5ce6e19ac"
EXPECTED = {
    "checkpoint-write": None,
    "preview-render": None,
    "out-created": [],
    "model-linked": ["model.splat"],
    "before-marker": ["model.splat", "preview.json"],
    "after-marker": ["model.splat", "preview.json", "receipt.json"],
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stop_at(edge, selected):
    if edge == selected:
        print(edge, flush=True)
        # Parent holds stdin open until SIGKILL. EOF is an error.
        os.read(0, 1)
        raise RuntimeError("Controller disconnected")


def install_hooks(stack, edge, out):
    """Apply real, process-local I/O hooks; the controller alone sends the signal."""
    real_link = os.link
    real_mkdir = Path.mkdir
    real_render = prepared.preview.render_frame
    real_temp = prepared.codec.NamedTemporaryFile

    def link(src, dest, *args, **kwargs):
        dest = Path(dest)
        if dest == out / "receipt.json":
            stop_at("before-marker", edge)
        result = real_link(src, dest, *args, **kwargs)
        if dest.parent == out:
            if dest.name == "model.splat":
                stop_at("model-linked", edge)
            if dest.name == "receipt.json":
                stop_at("after-marker", edge)
        return result

    def mkdir(path, *args, **kwargs):
        result = real_mkdir(path, *args, **kwargs)
        if path == out:
            stop_at("out-created", edge)
        return result

    def temp(*args, **kwargs):
        stream = real_temp(*args, **kwargs)
        if edge == "checkpoint-write" and kwargs.get("prefix") == ".splat-population-":
            real_write = stream.write

            def write(block):
                result = real_write(block)
                stream.flush()
                stop_at("checkpoint-write", edge)
                return result

            stream.write = write
        return stream

    def render(*args, **kwargs):
        stop_at("preview-render", edge)
        return real_render(*args, **kwargs)

    stack.enter_context(patch.object(os, "link", link))
    stack.enter_context(patch.object(Path, "mkdir", mkdir))
    stack.enter_context(patch.object(prepared.codec, "NamedTemporaryFile", temp))
    stack.enter_context(patch.object(prepared.preview, "render_frame", render))


def cpu_publish(args):
    from contextlib import ExitStack

    source = args.source
    assert digest(source / "model.splat") == CHECKPOINT
    assert digest(source / "preview.json") == PREVIEW
    header, arrays = prepared.codec.load(source / "model.splat", IDENTITY)
    spec = json.loads((source / "preview.json").read_bytes())
    receipt = dict(step=header["steps"], population=header["population"])
    session = SimpleNamespace(save=lambda path: prepared.codec.save(
        path, IDENTITY, header["steps"], header["runtime"], arrays))
    frame = np.zeros((1, 1, 3), np.float32)
    with ExitStack() as stack:
        stack.enter_context(patch.object(prepared, "preview_descriptor", return_value=spec))
        stack.enter_context(patch.object(prepared.preview, "render_frame",
                                         return_value=(frame, {"interactions": 0})))
        install_hooks(stack, args.edge, args.out)
        prepared.publish(args.out, {}, IDENTITY, {}, session, receipt, 0)


def kill_at(command, edge, cwd=ROOT, timeout=45):
    with subprocess.Popen(command, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as child:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(child.stdout, selectors.EVENT_READ)
                if not selector.select(timeout):
                    raise TimeoutError(edge)
                actual = child.stdout.readline().decode().strip()
            if actual != edge:
                raise RuntimeError(f"Expected {edge}, received {actual!r} (exit={child.poll()})")
            child.kill()
            child.communicate(timeout=10)
            assert child.returncode == -signal.SIGKILL
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=10)


def inventory(out):
    if not os.path.lexists(out):
        return None
    if out.is_symlink() or not out.is_dir():
        raise ValueError("Output is not a regular directory")
    entries = list(out.iterdir())
    if any(entry.is_symlink() or not entry.is_file() for entry in entries):
        raise ValueError("Unexpected output file type")
    names = sorted(entry.name for entry in entries)
    if not set(names) <= set(EXPECTED["after-marker"]):
        raise ValueError("Unexpected public output member")
    return {name: digest(out / name) for name in names}


def inspect_stage(folder, edge, expected, source_model):
    stage, = folder.glob(".splat-prepared-train-*")
    if stage.is_symlink() or not stage.is_dir():
        raise ValueError("Invalid private stage")
    if edge == "checkpoint-write":
        partial, = stage.iterdir()
        size = partial.stat().st_size
        if (partial.is_symlink() or not partial.is_file() or not partial.name.startswith(".splat-population-")
                or not 0 < size < source_model.stat().st_size):
            raise ValueError("Expected a partial staged population checkpoint")
        with source_model.open("rb") as original:
            if original.read(size) != partial.read_bytes():
                raise ValueError("Partial checkpoint is not the expected header")
        return {"partial_checkpoint_bytes": size}
    members = inventory(stage)
    staged_names = ["model.splat", "preview.json"] if edge == "preview-render" else EXPECTED["after-marker"]
    if members != {name: expected[name] for name in staged_names}:
        raise ValueError("Unexpected staged file content")
    return {"staged_members": staged_names}


def controller(args):
    report = {"phase": 348, "scope": "CPU publisher with authenticated step119 and a synthetic preview frame",
              "input_checkpoint_sha256": CHECKPOINT, "descriptor_sha256": IDENTITY,
              "publisher_sha256": digest(Path(prepared.__file__)), "cases": []}
    report["harness_sha256"] = digest(Path(__file__))
    assert digest(args.fixture / "descriptor.json") == IDENTITY
    cmd = [sys.executable, "-m", "mlx_gs.prepared_train_streamed", "--descriptor",
           str(args.fixture / "descriptor.json"), "--descriptor-sha256", IDENTITY,
           "--prepared", str(args.fixture / "prepared")]
    with TemporaryDirectory(prefix="phase348-cpu-") as temp:
        root = Path(temp)
        worker = [sys.executable, str(Path(__file__).resolve()), "--source", str(args.source), "--child"]
        control = root / "control"
        subprocess.run(worker + ["--out", str(control)], check=True, timeout=45)
        expected = inventory(control)
        assert expected["model.splat"] == CHECKPOINT and expected["preview.json"] == PREVIEW
        for edge, names in EXPECTED.items():
            folder = root / edge
            folder.mkdir()
            out = folder / "run"
            kill_at(worker + ["--out", str(out), "--edge", edge], edge)
            observed = inventory(out)
            assert observed == (None if names is None else {n: expected[n] for n in names})
            case = {"edge": edge, "signal": "SIGKILL", "public_files": names, "public_sha256": observed,
                    "private_stage": inspect_stage(folder, edge, expected, args.source / "model.splat")}
            if observed is not None:
                retry = subprocess.run(cmd + ["--out", str(out), "--steps", "1"], cwd=ROOT,
                                       capture_output=True, timeout=30)
                assert retry.returncode == 1 and b"Output path already exists" in retry.stderr
                assert inventory(out) == observed
                case["same_path_public_cli_rejected"] = True
            else:
                subprocess.run(worker + ["--out", str(out)], check=True, timeout=45)
                assert inventory(out) == expected
                case["same_path_cpu_republish_exact"] = True
            report["cases"].append(case)
        restored = root / "after-marker" / "run" / "model.splat"
        result = subprocess.run(cmd + ["--resume", str(restored), "--resume-sha256", CHECKPOINT,
                                "--validate-only"], cwd=ROOT, capture_output=True, check=True, timeout=120)
        validation = json.loads(result.stdout)
        assert validation["status"] == "PASS" and validation["start_step"] == 119
        assert validation["resume_sha256"] == CHECKPOINT and validation["target_validation"] == "all_views"
        report["public_restored_validation"] = {key: validation[key] for key in
                                                ("status", "start_step", "resume_sha256", "target_validation")}
    report["status"] = "PASS"
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The CPU qualification requires enabled assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--fixture", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--child", action="store_true")
    cli.add_argument("--edge", choices=EXPECTED)
    args = cli.parse_args()
    args.source = args.source.resolve()
    if args.fixture is not None:
        args.fixture = args.fixture.resolve()
    if args.child:
        cpu_publish(args)
    elif args.fixture is not None:
        controller(args)
    else:
        cli.error("Controller requires --fixture")
