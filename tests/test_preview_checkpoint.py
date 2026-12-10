"""CPU-only contract checks for the checkpoint preview command."""

from contextlib import redirect_stderr, redirect_stdout
import errno
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from mlx_gs import preview_checkpoint as preview
from mlx_gs.training import practical_checkpoint as codec


ROOT = Path(__file__).resolve().parents[1]


class PreviewCheckpointTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.checkpoint = self.root / "checkpoint.splat"
        self.descriptor = self.root / "preview.json"
        self.identity = sha256(b"test training identity").hexdigest()
        self.arrays = {name: np.zeros(shape, dtype=dtype) for name, (shape, dtype) in codec.layout(3).items()}
        self.arrays["ids"][:] = np.arange(3)
        self.arrays["parents"][:] = -1
        self.arrays["parameter_means"][:] = [[0, 0, 2], [.5, 0, 3], [0, .5, 4]]
        self.arrays["parameter_quaternions"][:, 0] = 1
        codec.save(self.checkpoint, self.identity, 600, {"next_id": 3}, self.arrays)
        self.spec = {
            "version": 1,
            "renderer": "bounded-sh0-v1",
            "checkpoint_sha256": self.file_sha(self.checkpoint),
            "identity": self.identity,
            "provenance": {"protocol_sha256": "a" * 64, "prepared_sha256": "b" * 64},
            "camera": {
                "id": "DSCF0001.JPG",
                "role": "train",
                "size": [256, 192],
                "intrinsics": [119., 120., 127.5, 95.5],
                "w2c": [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]],
            },
        }

    @staticmethod
    def file_sha(path):
        return sha256(path.read_bytes()).hexdigest()

    def write_descriptor(self):
        self.descriptor.write_text(json.dumps(self.spec), encoding="ascii")
        return self.file_sha(self.descriptor)

    def cli(self, digest, *options):
        # Validation or path rejection must stay usable without importing MLX,
        # even on a host where the real runtime is installed.
        guard = """
import sys
from importlib.abc import MetaPathFinder

class BlockMLX(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'mlx' or fullname.startswith('mlx.'):
            raise RuntimeError('unexpected MLX import in CPU test')

sys.meta_path.insert(0, BlockMLX())
from mlx_gs.preview_checkpoint import main
raise SystemExit(main())
"""
        return subprocess.run(
            [sys.executable, "-c", guard, "--descriptor", str(self.descriptor),
             "--descriptor-sha256", digest, "--checkpoint", str(self.checkpoint), *options],
            cwd=ROOT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True, text=True, check=False,
        )

    def test_load_returns_only_frozen_forward_fields(self):
        digest = self.write_descriptor()
        descriptor, header, params = preview.load_preview(self.descriptor, digest, self.checkpoint)
        self.assertEqual(descriptor["camera"], self.spec["camera"])
        self.assertEqual(header["identity"], self.identity)
        self.assertEqual(header["steps"], 600)
        self.assertEqual(set(params), set(codec.FIELDS))
        for name, actual in params.items():
            self.assertEqual(actual.dtype, np.float32)
            np.testing.assert_array_equal(actual, self.arrays["parameter_" + name])

    def test_descriptor_bytes_are_pinned_before_camera_is_usable(self):
        original = self.write_descriptor()
        descriptor, _, _ = preview.load_preview(self.descriptor, original, self.checkpoint)
        self.spec["camera"]["id"] = "DSCF0002.JPG"
        modified = self.write_descriptor()
        self.assertNotEqual(original, modified)
        self.assertEqual(descriptor["camera"]["id"], "DSCF0001.JPG")
        with self.assertRaises(ValueError):
            preview.load_preview(self.descriptor, original, self.checkpoint)

    def test_checkpoint_sha_identity_and_truncation_fail_independently(self):
        valid = self.checkpoint.read_bytes()
        self.spec["checkpoint_sha256"] = "b" * 64
        with self.assertRaises(ValueError):
            preview.load_preview(self.descriptor, self.write_descriptor(), self.checkpoint)
        self.spec["checkpoint_sha256"] = sha256(valid).hexdigest()
        self.spec["identity"] = "b" * 64
        with self.assertRaises(ValueError):
            preview.load_preview(self.descriptor, self.write_descriptor(), self.checkpoint)
        self.spec["identity"] = self.identity
        for artifact in (valid[:7], valid[:-1], valid + b"unexpected tail"):
            with self.subTest(bytes=len(artifact)):
                self.checkpoint.write_bytes(artifact)
                # Authenticate these exact bytes to reach the bounded v2 decoder.
                self.spec["checkpoint_sha256"] = sha256(artifact).hexdigest()
                with self.assertRaises(ValueError):
                    preview.load_preview(self.descriptor, self.write_descriptor(), self.checkpoint)

    def test_checkpoint_decode_uses_authenticated_snapshot(self):
        replacement = self.root / "replacement.splat"
        changed = {**self.arrays, "parameter_means": self.arrays["parameter_means"] + 100}
        codec.save(replacement, self.identity, 600, {"next_id": 3}, changed)
        descriptor_sha = self.write_descriptor()
        decode = codec.load

        def replace_during_decode(path, identity):
            self.checkpoint.write_bytes(replacement.read_bytes())
            return decode(path, identity)

        with patch.object(codec, "load", side_effect=replace_during_decode) as loader:
            _, _, params = preview.load_preview(self.descriptor, descriptor_sha, self.checkpoint)
        loader.assert_called_once()
        self.assertNotEqual(self.file_sha(self.checkpoint), self.spec["checkpoint_sha256"])
        np.testing.assert_array_equal(params["means"], self.arrays["parameter_means"])

    def test_authenticated_duplicate_descriptor_field_still_fails(self):
        data = json.dumps(self.spec).replace('"version": 1', '"version": 1, "version": 1', 1)
        self.descriptor.write_text(data, encoding="ascii")
        with self.assertRaisesRegex(ValueError, "Duplicate descriptor field"):
            preview.load_preview(self.descriptor, self.file_sha(self.descriptor), self.checkpoint)

    def test_corrected_descriptor_and_legacy_share_immutable_checkpoint(self):
        legacy = self.write_descriptor()
        _, header1, fields1 = preview.load_preview(self.descriptor, legacy, self.checkpoint)
        self.spec.update(version=2, renderer="bounded-sh0-keyfix-v2")
        corrected = self.write_descriptor()
        _, header2, fields2 = preview.load_preview(self.descriptor, corrected, self.checkpoint)
        self.assertNotEqual(legacy, corrected)
        self.assertEqual(header1, header2)
        for name in fields1:
            np.testing.assert_array_equal(fields1[name], fields2[name])
        check = self.cli(corrected, "--validate-only")
        self.assertEqual(check.returncode, 0, check.stderr)
        receipt = json.loads(check.stdout)
        self.assertEqual((receipt["version"], receipt["renderer"], receipt["descriptor_sha256"]),
                         (2, "bounded-sh0-keyfix-v2", corrected))

    def test_version_and_renderer_must_be_an_exact_registered_pair(self):
        for version, renderer in ((1, "bounded-sh0-keyfix-v2"), (2, "bounded-sh0-v1"),
                                  (3, "bounded-sh0-keyfix-v2"), (True, "bounded-sh0-v1"),
                                  (2, "unknown-renderer"), (2, [])):
            with self.subTest(version=version, renderer=renderer):
                self.spec.update(version=version, renderer=renderer)
                with self.assertRaisesRegex(ValueError, "Unsupported preview"):
                    preview.load_preview(self.descriptor, self.write_descriptor(), self.checkpoint)

    def test_corrected_guard_accepts_endpoint_and_rejects_nonfinite_depth_or_span(self):
        visible = np.array([True, True])
        kwargs = dict(xp=np, renderer="bounded-sh0-keyfix-v2")
        preview.check_depth_quantization(np.array([1, 40], dtype=np.float32), visible, **kwargs)
        for values in ([0, np.nan], [0, np.inf], [-preview.MAX_FLOAT32, preview.MAX_FLOAT32]):
            with self.subTest(values=values), np.errstate(over="ignore"), self.assertRaisesRegex(ValueError, "nonfinite"):
                preview.check_depth_quantization(np.array(values, dtype=np.float32), visible, **kwargs)

    def test_ineligible_cameras_are_rejected(self):
        base_camera = self.spec["camera"]
        bad_cameras = (
            {**base_camera, "role": "final"},
            {**base_camera, "size": [0, 192]},
            {**base_camera, "intrinsics": [0, 120, 127.5, 95.5]},
            {**base_camera, "w2c": [[-1., 0., 0., 0.], *base_camera["w2c"][1:]]},
            {**base_camera, "image": "/never/an/input.jpg"},
        )
        for camera in bad_cameras:
            with self.subTest(camera=camera):
                self.spec["camera"] = camera
                with self.assertRaises(ValueError):
                    preview.load_preview(self.descriptor, self.write_descriptor(), self.checkpoint)

    def test_float32_depth_key_carry_checks_visible_rows_only(self):
        values = np.array([1, 33], dtype=np.float32)
        with self.assertRaises(ValueError):
            preview.check_depth_quantization(values, np.array([True, True]), xp=np)
        preview.check_depth_quantization(values, np.array([True, False]), xp=np)
        preview.check_depth_quantization(np.array([1, 2], dtype=np.float32),
                                         np.array([True, True]), xp=np)
        preview.check_depth_quantization(np.array([], dtype=np.float32),
                                         np.array([], dtype=bool), xp=np)
        with self.assertRaises(ValueError):
            preview.check_depth_quantization(np.array([1, np.inf], dtype=np.float32),
                                             np.array([True, True]), xp=np)

    def test_publication_uses_the_verified_descriptor_and_no_image_asset(self):
        from PIL import Image

        descriptor_digest = self.write_descriptor()
        output = self.root / "new-preview"
        load = preview.load_preview

        def replace_descriptor(*args):
            verified = load(*args)
            self.spec["camera"]["id"] = "CHANGED.JPG"
            self.write_descriptor()
            return verified

        def example_render(descriptor, params):
            self.assertEqual(descriptor["camera"]["id"], "DSCF0001.JPG")
            self.assertEqual(set(params), set(codec.FIELDS))
            rgb = np.zeros((192, 256, 3), dtype=np.float32)
            rgb[..., 1] = 1
            return rgb, {"visible": 3}

        with (patch.object(preview, "load_preview", side_effect=replace_descriptor),
              patch.object(preview, "render_frame", side_effect=example_render) as render,
              redirect_stdout(StringIO())):
            result = preview.main(["--descriptor", str(self.descriptor), "--descriptor-sha256", descriptor_digest,
                                   "--checkpoint", str(self.checkpoint), "--out", str(output)])
        self.assertEqual(result, 0)
        render.assert_called_once()
        self.assertEqual(set(output.iterdir()), {output / "preview.png", output / "receipt.json"})
        receipt = json.loads((output / "receipt.json").read_text())
        self.assertEqual(receipt["descriptor_sha256"], descriptor_digest)
        self.assertEqual(receipt["camera_id"], "DSCF0001.JPG")
        self.assertEqual(receipt["png_sha256"], self.file_sha(output / "preview.png"))
        with Image.open(output / "preview.png") as image:
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, (256, 192))
            self.assertEqual(image.getpixel((0, 0)), (0, 255, 0))

    def test_validate_only_works_without_mlx_or_output_directory(self):
        digest = self.write_descriptor()
        result = self.cli(digest, "--validate-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsInstance(json.loads(result.stdout), dict)
        self.assertEqual(set(self.root.iterdir()), {self.descriptor, self.checkpoint})

    def test_directory_sync_failures_leave_preview_without_completion_receipt(self):
        descriptor_digest = self.write_descriptor()
        frame = np.zeros((192, 256, 3), dtype=np.float32)
        real_fsync = os.fsync
        order = ("output-before-marker", "parent-before-marker", "output-after-marker")
        for index, target in enumerate(order):
            with self.subTest(target=target):
                output = self.root / target
                marker = output / "receipt.json"
                seen = []

                def fail_selected_sync(fd):
                    info = os.fstat(fd)
                    if stat.S_ISDIR(info.st_mode):
                        if os.path.samestat(info, output.stat()):
                            operation = "output-after-marker" if marker.exists() else "output-before-marker"
                        else:
                            self.assertTrue(os.path.samestat(info, self.root.stat()))
                            self.assertFalse(marker.exists())
                            operation = "parent-before-marker"
                        seen.append(operation)
                        if operation == target:
                            raise OSError(errno.EIO, "synthetic directory sync failure")
                    return real_fsync(fd)

                stdout, stderr = StringIO(), StringIO()
                with (patch.object(preview, "render_frame", return_value=(frame, {"interactions": 0})),
                      patch.object(os, "fsync", side_effect=fail_selected_sync),
                      redirect_stdout(stdout), redirect_stderr(stderr)):
                    result = preview.main(["--descriptor", str(self.descriptor),
                                           "--descriptor-sha256", descriptor_digest,
                                           "--checkpoint", str(self.checkpoint), "--out", str(output)])
                self.assertEqual(result, 1)
                self.assertEqual(stdout.getvalue(), "")
                self.assertIn("synthetic directory sync failure", stderr.getvalue())
                self.assertEqual(seen, list(order[:index+1]))
                self.assertEqual(set(output.iterdir()), {output / "preview.png"})

    def test_output_created_during_render_is_preserved(self):
        out = self.root / "racing-writer"
        digest = self.write_descriptor()

        def create_contending_output(*_):
            out.mkdir()
            (out / "preview.png").write_bytes(b"first writer")
            return np.zeros((192, 256, 3), dtype=np.float32), {"interactions": 0}

        with (patch.object(preview, "render_frame", side_effect=create_contending_output),
              redirect_stderr(StringIO())):
            result = preview.main(["--descriptor", str(self.descriptor), "--descriptor-sha256", digest,
                                   "--checkpoint", str(self.checkpoint), "--out", str(out)])
        self.assertNotEqual(result, 0)
        self.assertEqual((out / "preview.png").read_bytes(), b"first writer")
        self.assertEqual(set(out.iterdir()), {out / "preview.png"})

    def test_existing_output_is_refused_before_metal(self):
        out = self.root / "already-present"
        out.mkdir()
        sentinel = out / "preview.png"
        sentinel.write_bytes(b"existing preview must survive")
        digest = self.write_descriptor()
        result = self.cli(digest, "--out", str(out))
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("unexpected MLX import", result.stderr)
        self.assertEqual(sentinel.read_bytes(), b"existing preview must survive")
        self.assertEqual(set(out.iterdir()), {sentinel})


if __name__ == "__main__":
    unittest.main()
