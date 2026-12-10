"""CPU regressions for prepared deterministic training and resume."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from mlx_gs import prepared_train as train
from mlx_gs import preview_checkpoint as preview
from mlx_gs.training import practical_checkpoint as codec


ROOT = Path(__file__).resolve().parents[1]


class PreparedTrainTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.artifact = self.root / "prepared.npz"
        self.descriptor = self.root / "descriptor.json"
        n, views, height, width = 128, 3, 16, 16
        self.arrays = {
            "means": np.tile(np.array([0., 0., 2.], dtype=np.float32), (n, 1)),
            "scales": np.full((n, 3), -2.9, dtype=np.float32),
            "quaternions": np.tile(np.array([1., 0., 0., 0.], dtype=np.float32), (n, 1)),
            "opacities": np.full((n, 1), -.25, dtype=np.float32),
            "sh_coeffs": np.zeros((n, 1, 3), dtype=np.float32),
            "W2C": np.tile(np.eye(4, dtype=np.float32), (views, 1, 1)),
            "intrinsics": np.tile(np.array([20., 20., 7.5, 7.5], dtype=np.float64), (views, 1)),
            "targets": np.zeros((views, height, width, 3), dtype=np.uint8),
        }
        self.arrays["targets"][1] = 255
        self.arrays["W2C"][1, 0, 3] = .5
        self.spec = {
            "version": 1,
            "backend": "deterministic-sh0-v1",
            "prepared_sha256": "",
            "protocol_sha256": "b" * 64,
            "size": [width, height],
            "seed": 17,
            "views": [{"id": f"camera-{i}", "role": "train"} for i in range(views)],
            "sampler_order": [2, 0, 1],
        }

    @staticmethod
    def file_sha(path):
        return sha256(path.read_bytes()).hexdigest()

    def write_descriptor(self):
        self.descriptor.write_text(json.dumps(self.spec), encoding="ascii")
        return self.file_sha(self.descriptor)

    def write_artifact(self, **changes):
        np.savez(self.artifact, **{**self.arrays, **changes})
        self.spec["prepared_sha256"] = self.file_sha(self.artifact)
        return self.write_descriptor()

    def write_resume(self, identity, *, steps=119, **changes):
        path = self.root / "resume.splat"
        path.unlink(missing_ok=True)
        n = len(self.arrays["means"])
        tensors = {name: np.zeros(shape, dtype=dtype) for name, (shape, dtype) in codec.layout(n).items()}
        for name in codec.FIELDS:
            tensors["parameter_" + name] = self.arrays[name]
        tensors["ids"][:] = np.arange(n)
        tensors["parents"][:] = -1
        runtime = dict(
            policy=dict(interval=120, growth=128, min_points=128, max_points=6144,
                        prune_opacity=.02, split_scale=.075),
            sampler_order=self.spec["sampler_order"], seed=self.spec["seed"], next_id=n,
            edits=steps // 120, rng=np.random.default_rng(self.spec["seed"]).bit_generator.state,
        )
        codec.save(path, identity, steps, {**runtime, **changes}, tensors)
        return path

    def load(self, digest):
        return train.load_prepared(self.descriptor, digest, self.artifact)

    def cli_args(self, digest, *extra):
        return ["--descriptor", str(self.descriptor), "--descriptor-sha256", digest,
                "--prepared", str(self.artifact), *extra]

    def cli_without_gpu(self, digest, *extra):
        guard = """
import sys
from importlib.abc import MetaPathFinder

class BlockMLX(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'mlx' or fullname.startswith('mlx.'):
            raise RuntimeError('unexpected MLX import in CPU test')

sys.meta_path.insert(0, BlockMLX())
from mlx_gs.prepared_train import main
raise SystemExit(main())
"""
        return subprocess.run(
            [sys.executable, "-c", guard, *self.cli_args(digest, *extra)],
            cwd=ROOT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True, text=True, check=False,
        )

    def test_authenticated_train_only_inputs_and_sampler(self):
        descriptor, arrays = self.load(self.write_artifact())
        self.assertEqual(descriptor["sampler_order"], [2, 0, 1])
        self.assertEqual(descriptor["views"], self.spec["views"])
        self.assertEqual(set(arrays), set(self.arrays))
        for key, values in arrays.items():
            self.assertEqual(values.dtype, self.arrays[key].dtype)
            np.testing.assert_array_equal(values, self.arrays[key])

    def test_descriptor_and_npz_raw_digests_are_distinct_guards(self):
        correct = self.write_artifact()
        self.spec["seed"] += 1
        self.write_descriptor()
        with self.assertRaises(ValueError):
            self.load(correct)
        self.spec["prepared_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            self.load(self.write_descriptor())

    def test_forbidden_roles_duplicate_ids_and_nonpermutation(self):
        self.write_artifact()
        original = self.spec.copy()
        invalid = (
            {"views": [{**row, "role": "final"} for row in original["views"]]},
            {"views": [{**row, "role": "dev"} for row in original["views"]]},
            {"views": [original["views"][0]] * 3},
            {"sampler_order": [2, 2, 1]},
            {"sampler_order": [2, 0, 3]},
            {"sampler_order": [2, False, 1]},
        )
        for changes in invalid:
            with self.subTest(changes=changes):
                self.spec = {**original, **changes}
                with self.assertRaises(ValueError):
                    self.load(self.write_descriptor())

    def test_camera_target_and_parameter_contracts(self):
        reflection = self.arrays["W2C"].copy()
        reflection[0, 0, 0] = -1
        invalid = (
            {"W2C": reflection},
            {"intrinsics": self.arrays["intrinsics"].astype(np.float32)},
            {"intrinsics": np.zeros_like(self.arrays["intrinsics"])},
            {"targets": self.arrays["targets"].astype(np.float32)},
            {"targets": self.arrays["targets"][:2]},
            {"opacities": np.full((128, 1), np.nan, dtype=np.float32)},
            {"extra": np.array([0])},
        )
        for changes in invalid:
            with self.subTest(member=next(iter(changes))):
                with self.assertRaises(ValueError):
                    self.load(self.write_artifact(**changes))

    def test_rehashed_truncated_npz_is_rejected(self):
        self.write_artifact()
        original = self.artifact.read_bytes()
        self.artifact.write_bytes(original[:-20])
        self.spec["prepared_sha256"] = self.file_sha(self.artifact)
        digest = self.write_descriptor()
        with self.assertRaisesRegex(ValueError, "Invalid prepared NumPy bundle"):
            self.load(digest)
        result = self.cli_without_gpu(digest, "--validate-only")
        self.assertEqual(result.returncode, 1)
        self.assertIn("not a zip file", result.stderr)
        self.assertNotIn("unexpected MLX import", result.stderr)

    def test_oversized_npy_shape_is_rejected_before_materialization(self):
        self.write_artifact()
        with ZipFile(self.artifact) as source:
            members = {name: source.read(name) for name in source.namelist()}
        header = BytesIO()
        np.lib.format.write_array_header_1_0(
            header, dict(descr="|u1", fortran_order=False, shape=(3, 16, 16, 100000)),
        )
        members["targets.npy"] = header.getvalue() + b"partial"
        with ZipFile(self.artifact, "w") as target:
            for name, data in members.items():
                target.writestr(name, data)
        self.spec["prepared_sha256"] = self.file_sha(self.artifact)
        with self.assertRaises(ValueError):
            self.load(self.write_descriptor())

    def test_compressed_prepared_zip_is_rejected(self):
        np.savez_compressed(self.artifact, **self.arrays)
        self.spec["prepared_sha256"] = self.file_sha(self.artifact)
        with self.assertRaises(ValueError):
            self.load(self.write_descriptor())

    def test_resume_uses_exact_descriptor_bytes_and_runtime(self):
        digest = self.write_artifact()
        path = self.write_resume(digest)
        snapshot = self.root / "verified.splat"
        header = train.load_resume(path, self.file_sha(path), self.spec, digest, snapshot)
        self.assertEqual(header["steps"], 119)
        self.assertEqual(header["identity"], digest)
        self.assertEqual(header["runtime"]["sampler_order"], [2, 0, 1])
        self.assertEqual(snapshot.read_bytes(), path.read_bytes())

    def test_resume_rejects_wrong_hash_identity_sampler_seed_and_edits(self):
        digest = self.write_artifact()
        path = self.write_resume(digest)
        with self.assertRaises(ValueError):
            train.load_resume(path, "0" * 64, self.spec, digest, self.root / "bad-sha.splat")
        invalid = (
            ("1" * 64, {}),
            (digest, {"sampler_order": [0, 1, 2]}),
            (digest, {"seed": 18}),
            (digest, {"edits": 1}),
            (digest, {"steps": 601}),
        )
        for index, (identity, changes) in enumerate(invalid):
            with self.subTest(changes=changes):
                path = self.write_resume(identity, **changes)
                with self.assertRaises(ValueError):
                    train.load_resume(path, self.file_sha(path), self.spec, digest,
                                      self.root / f"invalid-{index}.splat")

    def test_cpu_validates_resume_before_backend_import(self):
        digest = self.write_artifact()
        path = self.write_resume(digest)
        result = self.cli_without_gpu(digest, "--validate-only", "--resume", str(path),
                                      "--resume-sha256", self.file_sha(path))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsInstance(json.loads(result.stdout), dict)

    def test_validate_only_has_no_mlx_import_or_published_files(self):
        result = self.cli_without_gpu(self.write_artifact(), "--validate-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsInstance(json.loads(result.stdout), dict)
        self.assertEqual(set(self.root.iterdir()), {self.descriptor, self.artifact})

    def test_prepared_loader_consumes_the_same_authenticated_bytes(self):
        digest = self.write_artifact()
        snapshot = self.artifact.read_bytes()
        changed = BytesIO()
        np.savez(changed, **{**self.arrays, "targets": np.zeros_like(self.arrays["targets"])})
        read = preview.read_verified

        def replace_after_read(path, expected_hash, bound):
            data = read(path, expected_hash, bound)
            if path == self.artifact:
                self.artifact.write_bytes(changed.getvalue())
            return data

        with patch.object(preview, "read_verified", side_effect=replace_after_read):
            _, arrays = self.load(digest)
        self.assertNotEqual(self.artifact.read_bytes(), snapshot)
        np.testing.assert_array_equal(arrays["targets"], self.arrays["targets"])

    def test_requested_work_above_absolute_resume_limit_is_rejected_on_cpu(self):
        digest = self.write_artifact()
        path = self.write_resume(digest, steps=599)
        output = self.root / "out"
        result = self.cli_without_gpu(digest, "--resume", str(path), "--resume-sha256", self.file_sha(path),
                                      "--out", str(output), "--steps", "2")
        self.assertEqual(result.returncode, 1)
        self.assertIn("would exceed", result.stderr)
        self.assertNotIn("unexpected MLX import", result.stderr)
        self.assertFalse(output.exists())

    def test_preview_failure_preserves_unpublished_output(self):
        digest = self.write_artifact()
        source = self.write_resume(digest)
        saved = source.read_bytes()
        session = SimpleNamespace(save=lambda path: path.write_bytes(saved))
        output = self.root / "failed"
        with (patch.object(train, "train", return_value=(session, {"step": 119, "population": 128})),
              patch.object(preview, "render_frame", side_effect=ValueError("synthetic preview failure")),
              redirect_stderr(StringIO())):
            code = train.main(self.cli_args(digest, "--out", str(output), "--steps", "119"))
        self.assertEqual(code, 1)
        self.assertFalse(output.exists())
        self.assertEqual(source.read_bytes(), saved)

    def test_publication_binds_checkpoint_and_named_preview(self):
        digest = self.write_artifact()
        source = self.write_resume(digest)
        session = SimpleNamespace(save=lambda path: path.write_bytes(source.read_bytes()))
        output = self.root / "published"
        with (patch.object(train, "train", return_value=(session, {"step": 119, "population": 128})),
              patch.object(preview, "render_frame",
                           return_value=(np.zeros((16, 16, 3), dtype=np.float32), {"interactions": 23})),
              redirect_stdout(StringIO()) as stdout):
            code = train.main(self.cli_args(digest, "--out", str(output), "--steps", "119",
                                           "--preview-camera", "camera-1"))
        self.assertEqual(code, 0)
        self.assertEqual({p.name for p in output.iterdir()}, {"model.splat", "preview.json", "receipt.json"})
        receipt = json.loads((output / "receipt.json").read_bytes())
        self.assertEqual(receipt, json.loads(stdout.getvalue()))
        self.assertEqual(receipt["checkpoint_sha256"], self.file_sha(output / "model.splat"))
        self.assertEqual(receipt["preview_interactions"], 23)
        spec, header, _ = preview.load_preview(output / "preview.json", receipt["preview_descriptor_sha256"],
                                               output / "model.splat")
        self.assertEqual(header["identity"], digest)
        self.assertEqual(spec["camera"]["id"], "camera-1")
        self.assertEqual(spec["camera"]["role"], "train")
        np.testing.assert_array_equal(spec["camera"]["w2c"], self.arrays["W2C"][1])

    def test_middle_link_failure_does_not_publish_completion(self):
        digest = self.write_artifact()
        source = self.write_resume(digest)
        output = self.root / "incomplete"
        session = SimpleNamespace(save=lambda path: path.write_bytes(source.read_bytes()))
        link = os.link

        def fail_at_preview(source, target):
            if Path(target) == output / "preview.json":
                raise OSError("synthetic link failure")
            return link(source, target)

        with (patch.object(train, "train", return_value=(session, {"step": 119, "population": 128})),
              patch.object(preview, "render_frame",
                           return_value=(np.zeros((16, 16, 3), dtype=np.float32), {"interactions": 0})),
              patch.object(os, "link", side_effect=fail_at_preview), redirect_stderr(StringIO())):
            code = train.main(self.cli_args(digest, "--out", str(output), "--steps", "119"))
        self.assertEqual(code, 1)
        self.assertFalse((output / "receipt.json").exists())

    def test_receipt_directory_sync_failure_withdraws_completion(self):
        digest = self.write_artifact()
        source = self.write_resume(digest)
        output = self.root / "unsynced"
        session = SimpleNamespace(save=lambda path: path.write_bytes(source.read_bytes()))

        def fail_completion_sync(directory):
            if (directory / "receipt.json").exists():
                raise OSError("synthetic directory sync failure")

        with (patch.object(train, "train", return_value=(session, {"step": 119, "population": 128})),
              patch.object(preview, "render_frame",
                           return_value=(np.zeros((16, 16, 3), dtype=np.float32), {"interactions": 0})),
              patch.object(train, "sync_directory", side_effect=fail_completion_sync) as sync,
              redirect_stderr(StringIO())):
            code = train.main(self.cli_args(digest, "--out", str(output), "--steps", "119"))
        self.assertEqual(code, 1)
        self.assertEqual(sync.call_count, 3)
        self.assertEqual({path.name for path in output.iterdir()}, {"model.splat", "preview.json"})

    def test_existing_output_is_refused_before_backend_import(self):
        output = self.root / "already-there"
        output.mkdir()
        sentinel = output / "receipt.json"
        sentinel.write_bytes(b"first artifact")
        result = self.cli_without_gpu(self.write_artifact(), "--out", str(output), "--steps", "1")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("unexpected MLX import", result.stderr)
        self.assertEqual(sentinel.read_bytes(), b"first artifact")
        self.assertEqual(set(output.iterdir()), {sentinel})


if __name__ == "__main__":
    unittest.main()
