"""Verify and time fresh CPU PLY exports without distributing private assets."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from qualification_common import ROOT

sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from mlx_gs.training import practical_checkpoint as codec
from test_export_checkpoint_ply import fixture, independent_read


REAL_CHECKPOINT = "25ed362782bf1c4bb3a500ac5eaa519882ae5408c7f4f0ac05c137cee65521bc"
REAL_DESCRIPTOR = "e990705cd31f34cc6780423be28965485c09524f57c139bcabb0867679773137"
MODULE = "mlx_gs.export_checkpoint_ply"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def measure(folder, model, descriptor, spec, arrays, count):
    descriptor_sha = digest(descriptor)
    hashes = []
    durations = []
    audits = []
    for trial in range(3):
        out = folder / f"export-{trial}"
        start = perf_counter()
        run = subprocess.run([sys.executable, "-E", "-m", MODULE, "--checkpoint", str(model), "--descriptor",
                              str(descriptor), "--descriptor-sha256", descriptor_sha, "--out", str(out)],
                             cwd=ROOT, capture_output=True, check=True, timeout=60)
        durations.append(perf_counter() - start)
        receipt = json.loads((out / "receipt.json").read_bytes())
        ply = out / "model.ply"
        if (receipt != json.loads(run.stdout) or run.stderr or receipt["status"] != "PASS" or
                receipt["checkpoint_sha256"] != spec["checkpoint_sha256"] or receipt["identity"] != spec["identity"] or
                receipt["descriptor_sha256"] != descriptor_sha or receipt["population"] != count or
                receipt["ply_bytes"] != ply.stat().st_size or receipt["ply_sha256"] != digest(ply)):
            raise ValueError("Export evidence differs")
        check_start = perf_counter()
        payload = independent_read(ply, arrays)
        audits.append(perf_counter() - check_start)
        hashes.append(receipt["ply_sha256"])
    if len(set(hashes)) != 1:
        raise ValueError("Repeated PLY output differs")
    return dict(checkpoint_sha256=spec["checkpoint_sha256"], descriptor_sha256=descriptor_sha,
                vertices=count, payload_bytes=payload, ply_bytes=receipt["ply_bytes"], ply_sha256=hashes[0],
                process_wall_seconds=durations, independent_read_seconds=audits,
                median_process_seconds=median(durations), median_independent_read_seconds=median(audits),
                payload_mib_per_second=payload / 2**20 / median(durations))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase345-origin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new evidence path")
    real_model = args.phase345_origin / "model.splat"
    real_descriptor = args.phase345_origin / "preview.json"
    if digest(real_model) != REAL_CHECKPOINT or digest(real_descriptor) != REAL_DESCRIPTOR:
        raise ValueError("Phase 345 retained artifacts differ")
    spec = json.loads(real_descriptor.read_bytes())
    header, arrays = codec.load(real_model, spec["identity"])
    with TemporaryDirectory(prefix="phase354-ply-audit-") as temp:
        directory = Path(temp)
        kitchen = directory / "kitchen"
        kitchen.mkdir()
        real = measure(kitchen, real_model, real_descriptor, spec, arrays, header["population"])
        limit = directory / "limit"
        limit.mkdir()
        synthetic = measure(limit, *fixture(limit, codec.MAX_ROWS), codec.MAX_ROWS)
    with args.out.open("x") as stream:
        json.dump(dict(status="PASS", phase=354, backend="CPU", trials_per_workload=3,
                       independently_verified_payload_bytes=True,
                       real_kitchen=real, synthetic_codec_cap=synthetic),
                  stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
