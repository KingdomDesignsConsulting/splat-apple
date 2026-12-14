"""CPU-only SH0 PLY export and independent per-column byte comparison."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

from qualification_common import ROOT
sys.path.insert(0, str(ROOT))
from mlx_gs import export_checkpoint_ply
from mlx_gs.preview_checkpoint import read_verified, unique_object
from mlx_gs.training import practical_checkpoint

REPORT = "c0223433fcac0d49ddd599afd4574bcaa46b207362640d6b6348a286927ee505"
WORKER = "real_directional-room_4096x384x256_2_to-241"
PLY = "a2c8692f10792a0d61e85add4a8320a89ad8b4a3712ab7c237483a71496d07dc"
SIZE = 278942
COUNT = 4096
COLUMNS = ("x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 "
           "rot_0 rot_1 rot_2 rot_3").split()


def require(value, message):
    if not value:
        raise ValueError(message)


def check_columns(data, state):
    header = ("ply\nformat binary_little_endian 1.0\nelement vertex 4096\n"
              + "".join(f"property float {name}\n" for name in COLUMNS) + "end_header\n").encode("ascii")
    require(data.startswith(header) and len(data) == len(header) + 68 * COUNT, "Unexpected PLY schema")
    rows = np.frombuffer(data, dtype=[(name, "<f4") for name in COLUMNS], offset=len(header))
    columns = {}
    for key, names in [("means", COLUMNS[:3]), ("sh_coeffs", COLUMNS[6:9]), ("opacities", ["opacity"]),
                       ("scales", COLUMNS[10:13]), ("quaternions", COLUMNS[13:])]:
        values = state["parameter_" + key].reshape(COUNT, len(names))
        for name, value in zip(names, values.T, strict=True):
            columns[name] = value.tobytes()
    for name in ("nx", "ny", "nz"):
        columns[name] = bytes(COUNT * 4)
    for name in COLUMNS:
        require(rows[name].tobytes() == columns[name], "Column mismatch: " + name)
    return {name: sha256(columns[name]).hexdigest() for name in COLUMNS}


def run(report, out):
    proof = json.loads(read_verified(report, REPORT, 1 << 20), object_pairs_hook=unique_object)
    matrix = proof["matrix"]
    worker = proof["workers"][2]
    result = worker["result"]["result"]
    require(proof["phase"] == "468" and proof["status"] == worker["result"]["status"] == "PASS"
            and proof["lock_events"][-1]["event"] == "owner_closed"
            and matrix["exact_recovery"] and matrix["exact_phase380"] and matrix["tensor_count"] == 19
            and worker["name"] == WORKER and result["start_step"] == 239
            and matrix["endpoint"] == result["step"] == 241 and result["population"] == COUNT,
            "Unexpected recovered worker")
    artifacts = report.with_name(report.stem + "_artifacts")
    require(artifacts == Path(proof["artifacts"]), "Unexpected P468 root")
    folder = artifacts / (WORKER + ".private")
    require(folder.resolve(strict=True) == folder, "Linked source")
    model, preview = folder / "model.splat", folder / "preview.json"
    checkpoint, descriptor = result["checkpoint_sha256"], result["preview_descriptor_sha256"]

    def verify_inputs():
        read_verified(model, checkpoint, 1 << 20)
        read_verified(preview, descriptor, 16384)

    verify_inputs()
    header, state = practical_checkpoint.load(model, result["identity"])
    require(header["steps"] == 241 and header["population"] == COUNT and len(state) == 19, "Unexpected state")
    receipt = export_checkpoint_ply.export(out, preview, descriptor, model)
    saved = (out / "receipt.json").read_bytes()
    require(json.loads(saved, object_pairs_hook=unique_object) == receipt == dict(
        version=1, status="PASS", encoding="binary_little_endian", sh_degree=0,
        checkpoint_sha256=checkpoint, descriptor_sha256=descriptor, identity=result["identity"],
        population=COUNT, step=241, ply_sha256=PLY, ply_bytes=SIZE), "Unexpected PLY receipt")
    data = read_verified(out / "model.ply", PLY, SIZE)
    require(len(data) == SIZE, "Unexpected PLY length")
    columns = check_columns(data, state)
    verify_inputs()
    audit = dict(phase=472, status="PASS", report_sha256=REPORT, checkpoint_sha256=checkpoint,
                 preview_sha256=descriptor, receipt_sha256=sha256(saved).hexdigest(), step=241, rows=COUNT,
                 columns_sha256=columns, ply_sha256=PLY, ply_bytes=SIZE, image_reads=0, training_updates=0)
    with (out / "audit.json").open("x") as stream:
        json.dump(audit, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.report.absolute(), args.out.absolute())
