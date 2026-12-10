"""Read back authenticated SH0 exports with an independent byte-level parser."""
from hashlib import sha256
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from mlx_gs.export_checkpoint_ply import export
from mlx_gs.training import practical_checkpoint as codec


def fixture(folder, population=4):
    arrays = {key: np.zeros(shape, dtype=dtype) for key, (shape, dtype) in codec.layout(population).items()}
    arrays["ids"][:] = np.arange(population)
    arrays["parents"][:] = -1
    for field, values in {
        "means": (-0.0, 2.25, -1.75),
        "scales": (-2.0, -1.25, -4.125),
        "quaternions": (0.75, -0.5, 0.0, 0.25),
        "opacities": (-2.5,),
        "sh_coeffs": ((0.2, -0.1, 0.4),),
    }.items():
        arrays["parameter_" + field][:] = values
    arrays["parameter_means"][:, 1] += np.linspace(0, 1, population, dtype=np.float32)
    arrays["parameter_opacities"][1::2] = 5.5
    model = folder / "model.splat"
    identity = "deterministic-sh0-keyfix-v2:" + "3" * 64
    codec.save(model, identity, 9, {"next_id": population}, arrays)
    descriptor = folder / "preview.json"
    spec = {"version": 2, "renderer": "bounded-sh0-keyfix-v2", "identity": identity,
            "checkpoint_sha256": sha256(model.read_bytes()).hexdigest(),
            "provenance": {"prepared_sha256": "1" * 64, "protocol_sha256": "2" * 64},
            "camera": {"id": "train-0000", "role": "train", "size": [16, 16],
                       "intrinsics": [1, 1, 7.5, 7.5], "w2c": np.eye(4).tolist()}}
    descriptor.write_text(json.dumps(spec))
    return model, descriptor, spec, arrays


def independent_read(path, arrays):
    raw = path.read_bytes()
    header, payload = raw.split(b"end_header\n", 1)
    lines = header.splitlines()
    count = len(arrays["parameter_means"])
    properties = [b"x", b"y", b"z", b"nx", b"ny", b"nz", b"f_dc_0", b"f_dc_1", b"f_dc_2", b"opacity",
                  b"scale_0", b"scale_1", b"scale_2", b"rot_0", b"rot_1", b"rot_2", b"rot_3"]
    if (lines != [b"ply", b"format binary_little_endian 1.0", f"element vertex {count}".encode()]
                 + [b"property float " + field for field in properties] or len(payload) != count * 68):
        raise AssertionError("PLY schema or payload extent differs")
    for index, row in enumerate(struct.iter_unpack("<17I", payload)):
        expected = []
        for field in ("means", "sh_coeffs", "opacities", "scales", "quaternions"):
            tensor = arrays["parameter_" + field][index]
            expected.extend(struct.unpack(f"<{tensor.size}I", tensor.tobytes()))
            if field == "means":
                expected.extend((0, 0, 0))
        if row != tuple(expected):
            raise AssertionError(f"PLY differs at row {index}")
    return len(payload)


class ExportCheckpointPlyTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.model, self.descriptor, self.spec, self.arrays = fixture(self.folder)
        self.sha = sha256(self.descriptor.read_bytes()).hexdigest()

    def test_exact_bits_and_repeatable_publication(self):
        first = self.folder / "first"
        second = self.folder / "second"
        one = export(first, self.descriptor, self.sha, self.model)
        two = export(second, self.descriptor, self.sha, self.model)
        self.assertEqual({p.name for p in first.iterdir()}, {"model.ply", "receipt.json"})
        self.assertEqual(one, two)
        self.assertEqual(one, json.loads((first / "receipt.json").read_bytes()))
        path = first / "model.ply"
        self.assertEqual(independent_read(path, self.arrays), 4 * 68)
        self.assertEqual(one["ply_bytes"], path.stat().st_size)
        self.assertEqual(one["ply_sha256"], sha256(path.read_bytes()).hexdigest())

    def test_wrong_input_digest_and_wrong_backend_identity(self):
        out = self.folder / "out"
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            export(out, self.descriptor, "0" * 64, self.model)
        self.spec["identity"] = "deterministic-sh0-keyfix-v2:" + "4" * 64
        self.descriptor.write_text(json.dumps(self.spec))
        with self.assertRaisesRegex(ValueError, "identity or optimizer"):
            export(out, self.descriptor, sha256(self.descriptor.read_bytes()).hexdigest(), self.model)
        self.assertFalse(out.exists())

    def test_authenticated_truncated_model_and_existing_output(self):
        out = self.folder / "out"
        self.model.write_bytes(self.model.read_bytes()[:-1])
        self.spec["checkpoint_sha256"] = sha256(self.model.read_bytes()).hexdigest()
        self.descriptor.write_text(json.dumps(self.spec))
        with self.assertRaisesRegex(ValueError, "payload size"):
            export(out, self.descriptor, sha256(self.descriptor.read_bytes()).hexdigest(), self.model)
        self.assertFalse(out.exists())
        out.mkdir()
        marker = out / "existing"
        marker.write_bytes(b"preserve")
        with self.assertRaises(FileExistsError):
            export(out, self.descriptor, self.sha, self.model)
        self.assertEqual(marker.read_bytes(), b"preserve")

    def test_legacy_preview_descriptor(self):
        identity = "original-sh0-run"
        model = self.folder / "legacy.splat"
        codec.save(model, identity, 9, {"next_id": len(self.arrays["ids"])}, self.arrays)
        self.spec.update(version=1, renderer="bounded-sh0-v1", identity=identity,
                         checkpoint_sha256=sha256(model.read_bytes()).hexdigest())
        self.descriptor.write_text(json.dumps(self.spec))
        out = self.folder / "legacy"
        receipt = export(out, self.descriptor, sha256(self.descriptor.read_bytes()).hexdigest(), model)
        self.assertEqual(receipt["identity"], identity)
        self.assertEqual(independent_read(out / "model.ply", self.arrays), 4 * 68)

    def test_directory_sync_error_withholds_completion(self):
        out = self.folder / "uncommitted"
        for error_at in (0, 2):
            with self.subTest(error_at=error_at):
                error = OSError("Injected directory sync failure")
                effects = [None] * error_at + [error]
                with patch("mlx_gs.export_checkpoint_ply.sync_directory", side_effect=effects):
                    with self.assertRaisesRegex(OSError, "Injected directory sync failure"):
                        export(out, self.descriptor, self.sha, self.model)
                self.assertEqual({p.name for p in out.iterdir()}, {"model.ply"})
                out = self.folder / "uncommitted-marker"

    def test_codec_row_cap_rejects_before_payload(self):
        raw = self.model.read_bytes()
        size = struct.unpack("<I", raw[8:12])[0]
        header = json.loads(raw[44:44 + size])
        header["population"] = codec.MAX_ROWS + 1
        bad = json.dumps(header).encode()
        self.model.write_bytes(raw[:8] + struct.pack("<I", len(bad)) + sha256(bad).digest() + bad + raw[44 + size:])
        self.spec["checkpoint_sha256"] = sha256(self.model.read_bytes()).hexdigest()
        self.descriptor.write_text(json.dumps(self.spec))
        out = self.folder / "out"
        with self.assertRaisesRegex(ValueError, "identity or bounds"):
            export(out, self.descriptor, sha256(self.descriptor.read_bytes()).hexdigest(), self.model)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
