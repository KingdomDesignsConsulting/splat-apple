"""CPU-only, read-only audit of the retained Phase 287 quaternion failure."""
import argparse
import hashlib
import json
import re
import struct
from pathlib import Path

CASE = "real_bonsai_4096x256x192_1_sh0"
PREFIX = "phase287-appearance-"
PINS = {
    PREFIX + "1.json": "66733b7b2542607e079c35c7cd0a4a0266c7f63647597c4ff5b909c621f7dccc",
    PREFIX + "2.json": "49e31c61a94e5fc515f4d1d010df119faf503843c2803be2a509e84cd6dbf14f",
    PREFIX + "3.json": "c67f93fb7332b7091bb744f0c2905b0936297c50fd09c85f3bbfc944653728a3",
    PREFIX + "1_artifacts/" + CASE + ".log": "5e136359bff08436f0e9c4a90e22294b73db819ec82086ce020809a709fbbd3f",
    PREFIX + "3_artifacts/" + CASE + ".json": "712c3a95a7a83d21a4415a84c1c7184519a01cd91d51688427a6aaec31f9d38d",
    PREFIX + "1_artifacts/" + CASE + ".private.splat": "05e071131b2166d57857b50df9425f9428af9325c07676eaedf9d8944abe014c",
    PREFIX + "3_artifacts/" + CASE + ".private.splat": "6059bb6c463824d5cc9a3b7e1b5337c3dec522911cae1d376696151847f4b019",
}


def checkpoint(data, row):
    length, = struct.unpack_from("<I", data, 8)
    encoded = data[44:44 + length]
    if data[:8] != b"SPLATGS2" or hashlib.sha256(encoded).digest() != data[12:44]:
        raise ValueError("Invalid checkpoint header")
    header = json.loads(encoded)
    count = header["population"]
    fields = {"means": 3, "scales": 3, "quaternions": 4, "opacities": 1, "sh_coeffs": 3}
    layout = [(prefix + "_" + key, "f" * size) for prefix in ("parameter", "m", "v")
              for key, size in fields.items()]
    layout.extend([("ids", "q"), ("parents", "q"), ("score", "f"), ("observations", "I")])
    offset = 44 + length
    values = {}
    for key, fmt in layout:
        stride = struct.calcsize("<" + fmt)
        raw = data[offset:offset + count * stride]
        if hashlib.sha256(raw).hexdigest() != header["checksums"][key]:
            raise ValueError("Tensor checksum mismatch: " + key)
        if key in {"ids", "parents"}:
            values[key] = [item[0] for item in struct.iter_unpack("<q", raw)]
        elif key.endswith("_quaternions"):
            values[key] = struct.unpack_from("<" + fmt, raw, row * stride)
        offset += len(raw)
    if offset != len(data):
        raise ValueError("Unexpected bytes at end of checkpoint")
    ids = values.pop("ids")
    parents = values.pop("parents")
    sampler = header["runtime"]["sampler_order"]
    return dict(step=header["steps"], population=count, camera=sampler[header["steps"] % len(sampler)],
                row=row, stable_id=ids[row], parent=parents[row],
                children_of_parent=[i for i,p in zip(ids, parents) if p == parents[row]],
                parent_of_5150=parents[ids.index(5150)], **values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence_dir", type=Path)
    root = parser.parse_args().evidence_dir
    data = {}
    for name, pin in PINS.items():
        contents = (root / name).read_bytes()
        if hashlib.sha256(contents).hexdigest() != pin:
            raise ValueError("Private evidence does not match pinned digest: " + name)
        data[name] = contents
    log = data[PREFIX + "1_artifacts/" + CASE + ".log"].decode()
    mismatches = []
    for row, col, actual, desired in re.findall(r"\[(\d+), (\d+)\]: (\S+) \(ACTUAL\), (\S+) \(DESIRED\)", log):
        tolerance = 8e-6 + 3e-4 * abs(float(desired))
        delta = abs(float(actual) - float(desired))
        mismatches.append(dict(row=int(row), column=int(col), delta=delta, tolerance=tolerance,
                               fraction_of_tolerance=delta / tolerance))
    if len(mismatches) != 2 or len({m["row"] for m in mismatches}) != 1:
        raise ValueError("Unexpected original assertion format")
    row = mismatches[0]["row"]
    result = {"case": CASE, "mismatches": mismatches}
    for run, label in [(1, "failed_attempt"), (3, "fresh_retry")]:
        result[label] = checkpoint(data[f"{PREFIX}{run}_artifacts/{CASE}.private.splat"], row)
    result["retry_recovery"] = json.loads(data[PREFIX + "3_artifacts/" + CASE + ".json"])["result"]["recovery"]
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
