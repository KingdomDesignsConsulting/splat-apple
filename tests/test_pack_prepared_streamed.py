"""Portable CPU tests for the streamed training bundle authoring entry point."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import tracemalloc
import unittest
from unittest.mock import patch

import numpy as np

from mlx_gs import pack_prepared_streamed as packer
from mlx_gs import prepared_train, prepared_train_streamed
from mlx_gs.training import directional_identity, keyfix_identity, practical_checkpoint


class PackPreparedStreamedTest(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.source = self.root / "source"
        self.source.mkdir()

    def source_manifest(self, size=(4, 3), count=3):
        shapes = practical_checkpoint.SHAPES
        population = prepared_train.POLICY["min_points"]
        arrays = {k: np.zeros((population, *shape), dtype=np.float32)
                  for k, shape in zip(practical_checkpoint.FIELDS, shapes)}
        arrays["quaternions"][:, 0] = 1
        arrays["W2C"] = np.broadcast_to(np.eye(4, dtype=np.float32), (count, 4, 4)).copy()
        arrays["intrinsics"] = np.broadcast_to([10., 10., 0., 0.], (count, 4)).copy()
        geometry = self.source / "geometry.npz"
        np.savez(geometry, **arrays)
        frame_bytes = size[0] * size[1] * 3
        self.frames = []
        views = []
        for index in range(count):
            file = self.source / f"frame {index:03d}.rgb"
            payload = bytes((index % 256,)) * frame_bytes
            file.write_bytes(payload)
            self.frames.append(file)
            views.append(dict(id=f"view-{index}", role="train", encoding="rgb8", file=file.name,
                              sha256=sha256(payload).hexdigest()))
        return dict(version=1, size=list(size), seed=20402, sampler_order=list(reversed(range(count))),
                    views=views, protocol_sha256="b"*64,
                    geometry=dict(file=geometry.name, sha256=sha256(geometry.read_bytes()).hexdigest()))

    def manifest_file(self, source):
        file = self.root / "manifest.json"
        payload = packer.canonical_json(source)
        file.write_bytes(payload)
        return file, sha256(payload).hexdigest()

    def invoke(self, source, out=None):
        file, digest = self.manifest_file(source)
        return packer.pack(self.source, file, digest, out or (self.root / "bundle"))

    def test_portable_cli_and_exact_repack(self):
        source = self.source_manifest()
        first = self.root / "bundle"
        file, digest = self.manifest_file(source)
        args = ["--source-dir", str(self.source), "--source-manifest", str(file),
                "--source-manifest-sha256", digest, "--out", str(first)]
        run = subprocess.run([sys.executable, "-E", "-m", packer.__name__, *args],
                             text=True, capture_output=True, check=True)
        receipt = json.loads(run.stdout)
        self.assertEqual(receipt, json.loads((first / "receipt.json").read_bytes()))
        second = self.root / "again"
        self.assertEqual(self.invoke(source, second), receipt)
        for path in first.rglob("*"):
            if path.is_file():
                self.assertEqual(path.read_bytes(), (second / path.relative_to(first)).read_bytes())
        with prepared_train_streamed.open_prepared(first / "descriptor.json", receipt["descriptor_sha256"],
                                                   first / "prepared") as (descriptor, arrays):
            self.assertEqual(descriptor["sampler_order"], [2, 1, 0])
            prepared = arrays["targets"]
            for index in range(3):
                self.assertEqual(prepared[index].tobytes(), self.frames[index].read_bytes())
        with self.assertRaises(ValueError):
            prepared[0]

    def test_explicit_corrected_backend_binds_common_checkpoint_identity(self):
        source = self.source_manifest()
        manifest, source_digest = self.manifest_file(source)
        ordinary = self.invoke(source)
        out = self.root / "corrected"
        corrected = packer.pack(self.source, manifest, source_digest, out, backend=keyfix_identity.BACKEND)
        self.assertEqual(corrected["descriptor_version"], 3)
        self.assertEqual(corrected["prepared_sha256"], ordinary["prepared_sha256"])
        self.assertEqual(corrected["checkpoint_identity"], keyfix_identity.checkpoint_identity(corrected["descriptor_sha256"]))
        self.assertEqual(ordinary["descriptor_version"], 2)
        self.assertEqual(ordinary["checkpoint_identity"], ordinary["descriptor_sha256"])
        validation = subprocess.run([sys.executable, "-E", "-m", "mlx_gs.prepared_train_streamed",
            "--descriptor", str(out / "descriptor.json"), "--descriptor-sha256", corrected["descriptor_sha256"],
            "--prepared", str(out / "prepared"), "--validate-only"], text=True, capture_output=True, check=True)
        result = json.loads(validation.stdout)
        self.assertEqual(result["version"], 3)
        self.assertEqual(result["identity"], corrected["checkpoint_identity"])
        self.assertEqual(result["training_descriptor_sha256"], corrected["descriptor_sha256"])
        self.assertEqual(result["target_validation"], "all_views")

        directional = packer.pack(self.source, manifest, source_digest, self.root / "directional",
                                  backend=directional_identity.BACKEND)
        self.assertEqual(directional["descriptor_version"], 4)
        self.assertEqual(directional["prepared_sha256"], ordinary["prepared_sha256"])
        self.assertEqual(directional["checkpoint_identity"],
                         directional_identity.checkpoint_identity(directional["descriptor_sha256"]))

    def test_authenticates_png_and_jpeg_as_exact_rgb_from_owned_source_bytes(self):
        from PIL import Image

        source = self.source_manifest()
        for index, encoding in enumerate(("png", "jpeg"), 1):
            file = self.source / f"source-{index}.{encoding}"
            Image.new("RGB", (4,3), (106, 17, 57)).save(file, format=encoding.upper())
            source["views"][index].update(file=file.name, encoding=encoding, sha256=sha256(file.read_bytes()).hexdigest())
            self.frames[index] = file
        bundle = self.root / "bundle"
        receipt = self.invoke(source)
        self.assertEqual(receipt["source_encodings"], ["jpeg", "png", "rgb8"])
        self.assertEqual(set(receipt["decoder"]["codecs"]), {"jpeg", "png"})
        with prepared_train_streamed.open_prepared(bundle / "descriptor.json", receipt["descriptor_sha256"],
                                                   bundle / "prepared") as (_, arrays):
            for index in (1,2):
                with Image.open(self.frames[index]) as decoded:
                    self.assertEqual(arrays["targets"][index].tobytes(), decoded.tobytes())

    def test_rejects_encoded_format_size_and_orientation_mismatch(self):
        from PIL import Image

        source = self.source_manifest()
        file = self.source / "wrong.png"
        Image.new("RGB", (5, 3)).save(file, format="PNG")
        source["views"][0].update(file=file.name, encoding="png", sha256=sha256(file.read_bytes()).hexdigest())
        with self.assertRaisesRegex(ValueError, "target size"):
            self.invoke(source)
        source["views"][0]["encoding"] = "jpeg"
        with self.assertRaises(OSError):
            self.invoke(source)
        img = Image.new("RGB", (4, 3))
        exif = img.getexif()
        exif[274] = 6
        img.save(file, format="JPEG", exif=exif)
        source["views"][0]["sha256"] = sha256(file.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "already oriented"):
            self.invoke(source)
        self.assertFalse((self.root / "bundle").exists())

    def test_over_64_mib_keeps_bounded_host_allocation(self):
        size, count = (1024, 1024), 23
        source = self.source_manifest(size=size, count=count)
        total = size[0] * size[1] * 3 * count
        self.assertGreater(total, prepared_train.BUNDLE_LIMIT)
        tracemalloc.start()
        try:
            receipt = self.invoke(source)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 24 * 2**20)
        self.assertEqual(receipt["target_bytes"], total)
        self.assertEqual(receipt["target_shards"], 2)
        bundle = self.root / "bundle"
        with prepared_train_streamed.open_prepared(bundle / "descriptor.json", receipt["descriptor_sha256"],
                                                   bundle / "prepared") as (_, arrays):
            arrays["targets"].validate_all()
            for index in (0, 15, 16, count-1):
                self.assertEqual(arrays["targets"][index].tobytes(), self.frames[index].read_bytes())

    def test_rejects_source_escape_roles_and_duplicate_views(self):
        for field, value in (("file", "../escape.rgb"), ("file", "/abs.rgb"), ("role", "final"),
                             ("id", "view-1"), ("encoding", "unknown")):
            with self.subTest(field=field, value=value):
                source = self.source_manifest()
                source["views"][0][field] = value
                with self.assertRaises(ValueError):
                    self.invoke(source)
                self.assertFalse((self.root / "bundle").exists())

    def test_rejects_target_hash_and_length_changes(self):
        source = self.source_manifest()
        self.frames[1].write_bytes(bytes(36))
        with self.assertRaisesRegex(ValueError, "identity differs"):
            self.invoke(source)
        short = bytes(35)
        self.frames[1].write_bytes(short)
        source["views"][1]["sha256"] = sha256(short).hexdigest()
        with self.assertRaisesRegex(ValueError, "Unexpected RGB byte length"):
            self.invoke(source)
        self.assertFalse((self.root / "bundle").exists())

    def test_rejects_symlinked_regular_assets_and_fifo(self):
        source = self.source_manifest()
        first = self.frames[0]
        data = first.read_bytes()
        outside = self.root / "outside.rgb"
        outside.write_bytes(data)
        first.unlink()
        first.symlink_to(outside)
        with self.assertRaises(OSError):
            self.invoke(source)
        first.unlink()
        os.mkfifo(first)
        with self.assertRaisesRegex(ValueError, "regular prepared file"):
            self.invoke(source)
        self.assertFalse((self.root / "bundle").exists())

    def test_rejects_source_output_alias_and_manifest_mutation(self):
        source = self.source_manifest()
        alias = self.root / "alias"
        alias.symlink_to(self.source, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "outside"):
            self.invoke(source, alias / "bundle")
        file, digest = self.manifest_file(source)
        file.write_bytes(file.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            packer.pack(self.source, file, digest, self.root / "bundle")

    def test_rejects_case_aliased_source_ancestor(self):
        source = self.source_manifest()
        alias = self.source.with_name(self.source.name.upper())
        if not alias.is_dir() or not alias.samefile(self.source):
            self.skipTest("Case-sensitive test volume")
        child = alias / "nested"
        child.mkdir()
        with self.assertRaisesRegex(ValueError, "outside"):
            self.invoke(source, child / "bundle")
        self.assertFalse((child / "bundle").exists())

    def test_failed_publication_does_not_emit_receipt(self):
        source = self.source_manifest()
        original = os.link

        def fail_descriptor(first, second):
            if second.name == "descriptor.json":
                raise OSError("injected disk failure")
            return original(first, second)

        destination = self.root / "bundle"
        with patch.object(packer.os, "link", side_effect=fail_descriptor):
            with self.assertRaisesRegex(OSError, "injected"):
                self.invoke(source, destination)
        self.assertTrue(destination.is_dir())
        self.assertFalse((destination / "receipt.json").exists())
        self.assertFalse(list(self.root.glob(".splat-streamed-pack-*")))
        with self.assertRaisesRegex(ValueError, "new"):
            self.invoke(source, destination)

    def test_final_directory_sync_failure_removes_own_completion_marker(self):
        source = self.source_manifest()
        output = self.root / "bundle"
        actual_sync = packer.sync_directory
        synced_parent = False

        def fail_after_marker(directory):
            nonlocal synced_parent
            if directory == self.root.resolve():
                self.assertFalse((output / "receipt.json").exists())
                synced_parent = True
            if directory == output.resolve() and (output / "receipt.json").exists():
                self.assertTrue(synced_parent)
                raise OSError("injected receipt sync failure")
            actual_sync(directory)

        with patch.object(packer, "sync_directory", side_effect=fail_after_marker):
            with self.assertRaisesRegex(OSError, "receipt sync"):
                self.invoke(source, output)
        self.assertEqual({member.name for member in output.iterdir()}, {"prepared", "descriptor.json"})

    def test_rejects_malformed_geometry_before_publish(self):
        source = self.source_manifest()
        geometry = self.source / source["geometry"]["file"]
        np.savez(geometry, means=np.zeros((128, 3), dtype=np.float32))
        source["geometry"]["sha256"] = sha256(geometry.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "seven stored"):
            self.invoke(source)
        self.assertFalse((self.root / "bundle").exists())


if __name__ == "__main__":
    unittest.main()
