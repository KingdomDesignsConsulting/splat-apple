"""Check the recovered-only 475G PLY and PNG through an independent binary decoder.

Run in Phases/active with the source-bound interpreter. --export must name an
existing public export unless --create is given, in which case it must be new.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

from PIL import Image

EXPORTER = "08daee9dea366fe6e70c6cf187f907503ff35c88054bc97ff39d52bd5a7353ac"
BACKEND = "deterministic-sh0-keyfix-v2"
COLUMNS = "x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()


def check(ok, label):
    if not ok:
        raise ValueError(label)


def digest(data):
    return sha256(data).hexdigest()


def read(path, pin=None, limit=4 << 20):
    check(path.resolve(strict=True) == path and path.is_file() and 0 < path.stat().st_size <= limit,
          "Invalid input: " + path.name)
    data = path.read_bytes()
    check(len(data) <= limit and (pin is None or digest(data) == pin), "Identity: " + path.name)
    return data


def tensors(blob, identity):
    magic, n, header_digest = struct.unpack_from("<8sI32s", blob)
    check(magic == b"SPLATGS2" and 0 < n <= 16384, "Codec header bounds")
    start = 44+n
    encoded = blob[44:start]
    check(sha256(encoded).digest() == header_digest, "Header checksum")
    meta = json.loads(encoded)
    rows = meta["population"]
    runtime = meta["runtime"]
    check(meta["version"] == 2 and meta["sh"] == 0 and 128 <= rows <= 6144 and
          meta["identity"] == identity and meta["steps"] == 255 and runtime["edits"] == 2 and
          runtime["seed"] == 20402 and sorted(runtime["sampler_order"]) == list(range(255)),
          "Training identity or endpoint")
    strides = {"means": 12, "scales": 12, "quaternions": 16, "opacities": 4, "sh_coeffs": 12}
    layout = {p+"_"+k: v for p in ("parameter", "m", "v") for k,v in strides.items()}
    layout.update(ids=8, parents=8, score=4, observations=4)
    check(layout.keys() == meta["checksums"].keys(), "Tensor inventory")
    arrays = {}
    for key, stride in layout.items():
        data = blob[start:start+rows*stride]
        check(len(data) == rows*stride and digest(data) == meta["checksums"][key], "Tensor checksum: " + key)
        arrays[key] = data
        start += len(data)
    check(start == len(blob), "Trailing checkpoint data")
    return meta, arrays


def verify_ply(data, n, arrays):
    header = ("ply\nformat binary_little_endian 1.0\nelement vertex " + str(n) + "\n"
              + "".join("property float "+k+"\n" for k in COLUMNS) + "end_header\n").encode()
    check(data.startswith(header) and len(data) == len(header) + 68*n, "PLY schema or length")
    columns = {name: sha256() for name in COLUMNS}
    for i in range(n):
        def row(field, stride):
            return arrays["parameter_"+field][stride*i:stride*(i+1)]
        expected = (row("means",12) + bytes(12) + row("sh_coeffs",12) + row("opacities",4)
                    + row("scales",12) + row("quaternions",16))
        offset = len(header) + i*68
        actual = data[offset:offset+68]
        check(actual == expected, "Vertex mismatch at " + str(i))
        for j,name in enumerate(COLUMNS):
            columns[name].update(actual[4*j:4*j+4])
    return {name:h.hexdigest() for name,h in columns.items()}


def verify(report, pin, export, create):
    proof = json.loads(read(report, pin, 16 << 20))
    matrix = proof["matrix"]
    check(proof["phase"] == "475G" and proof["status"] == "PASS" and proof["reused"] == 0 and
          proof["executed_verified"] == 4 and proof["lock_events"][-1]["event"] == "owner_closed" and
          proof["peak_admitted_pct"] <= 15 and matrix["train_views"] == matrix["endpoint"] == 255 and
          matrix["endpoint_fields"] == 19 and matrix["updates"] == 510 and matrix["exact_recovery"] and
          matrix["dev_reads"] == matrix["final_reads"] == 0, "Require a passing fresh workflow")
    root = report.with_name(report.stem+"_artifacts")
    check(root == Path(proof["artifacts"]), "Artifact location")
    names = ["real_repaired-room_4096x384x256_"+str(i)+"_"+mode for i,mode in
             enumerate(("reference","before-edit","resumed","preview"))]
    check([w["name"] for w in proof["workers"]] == names and
          all(w["result"]["status"] == "PASS" for w in proof["workers"]) and
          [w["result"]["result"] for w in proof["workers"]] == matrix["rows"], "Worker binding")
    ref, prefix, recovered, preview = matrix["rows"]
    check(ref["checkpoint_sha256"] == recovered["checkpoint_sha256"] == preview["checkpoint_sha256"] and
          ref["preview_descriptor_sha256"] == recovered["preview_descriptor_sha256"] and
          ref["preview_frame_sha256"] == recovered["preview_frame_sha256"] == preview["preview_frame_sha256"]
          and prefix["events"] + recovered["events"] == ref["events"]
          and [e["step"] for e in ref["events"]] == [120,240]
          and prefix["view_indices"] + recovered["view_indices"] == ref["view_indices"],
          "Resume differs from uninterrupted training")
    model_pin, desc_pin = recovered["checkpoint_sha256"], recovered["preview_descriptor_sha256"]
    folder = root / (names[2]+".private")
    model, desc = folder / "model.splat", folder / "preview.json"
    identity = BACKEND + ":" + proof["workers"][2]["result"]["job"]["descriptor_sha256"]
    descriptor = json.loads(read(desc, desc_pin))
    check(descriptor["identity"] == identity and descriptor["checkpoint_sha256"] == model_pin and
          descriptor["camera"]["id"] == "train-0251" and descriptor["camera"]["role"] == "train" and
          descriptor["camera"]["size"] == [384,256], "Preview descriptor")
    payload = read(model, model_pin)
    meta, arrays = tensors(payload, identity)
    n = meta["population"]
    check(n == recovered["population"] and meta["runtime"]["sampler_order"] == ref["view_indices"] and
          payload == read(root / (names[0]+".private") / "model.splat", model_pin), "Cold recovery")
    image_folder = root / (names[3]+".private")
    png = image_folder / "preview.png"
    visible = json.loads(read(image_folder / "receipt.json", preview["receipt_sha256"]))
    check(visible["step"] == 255 and visible["camera_id"] == "train-0251" and
          visible["checkpoint_sha256"] == model_pin and visible["descriptor_sha256"] == desc_pin and
          visible["png_sha256"] == preview["png_sha256"] and
          visible["frame_sha256"] == recovered["preview_frame_sha256"], "PNG provenance")
    from io import BytesIO
    with Image.open(BytesIO(read(png, preview["png_sha256"])), formats=("PNG",)) as im:
        check(im.size == (384,256) and im.mode == "RGB" and im.n_frames == 1, "Preview format")
        rgb = digest(im.tobytes())
    check(rgb == preview["decoded_rgb_sha256"], "Preview RGB")
    if create:
        check(not os.path.lexists(export), "Use a new public export directory")
        read(Path.cwd() / "mlx_gs/export_checkpoint_ply.py", EXPORTER)
        cmd = [sys.executable, "-B", "-E", "-m", "mlx_gs.export_checkpoint_ply", "--descriptor", str(desc),
               "--descriptor-sha256", desc_pin, "--checkpoint", str(model), "--out", str(export)]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        check(result.returncode == 0, "Export failed: " + result.stderr)
    receipt_bytes = read(export / "receipt.json")
    receipt = json.loads(receipt_bytes)
    data = read(export / "model.ply")
    check(not create or json.loads(result.stdout) == receipt, "Public export receipt")
    check(receipt == dict(version=1,status="PASS",encoding="binary_little_endian",sh_degree=0,
                          checkpoint_sha256=model_pin,descriptor_sha256=desc_pin,identity=identity,
                          population=n,step=255,ply_sha256=digest(data),ply_bytes=len(data)), "Export metadata")
    columns = verify_ply(data, n, arrays)
    check(read(model, model_pin) == payload and read(desc, desc_pin), "Inputs changed")
    return dict(phase="475G", status="PASS", report_sha256=pin, source_sha256=digest(Path(__file__).read_bytes()),
                checkpoint_sha256=model_pin, preview_sha256=desc_pin, checkpoint_tensors=len(arrays),
                preview_png_sha256=preview["png_sha256"], decoded_rgb_sha256=rgb, preview_camera="train-0251",
                ply_sha256=digest(data), ply_bytes=len(data), receipt_sha256=digest(receipt_bytes),
                columns_sha256=columns, step=255, rows=n, source_image_reads=0, training_updates=0)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "export", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--report-sha256", required=True)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    check(not os.path.lexists(args.out), "Use a new audit file")
    result_ = verify(args.report.absolute(), args.report_sha256, args.export.absolute(), args.create)
    with args.out.open("x") as stream:
        json.dump(result_, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(digest(args.out.read_bytes()))
