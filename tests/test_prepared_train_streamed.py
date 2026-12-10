"""CPU tests for streamed prepared targets, backend dispatch and resume identity."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from mlx_gs import prepared_train as v1
from mlx_gs import prepared_train_streamed as stream
from mlx_gs.training import directional_identity, keyfix_identity
from mlx_gs.training import practical_checkpoint as codec


def dump(path, value):
    data = json.dumps(value, sort_keys=True).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class StreamedTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.n = 17
        self.w = 16
        self.h = 12
        self.frames = np.random.default_rng(41).integers(0, 256, (self.n, self.h, self.w, 3), dtype=np.uint8)
        self.geometry = {field: np.zeros((128, *tail), dtype="<f4") for field, tail in zip(codec.FIELDS, codec.SHAPES)}
        self.geometry.update(W2C=np.tile(np.eye(4, dtype="<f4"), (self.n,1,1)),
                             intrinsics=np.tile([9.,9.,7.5,5.5], (self.n,1)))
        np.savez(self.root/"geometry.npz", **self.geometry)
        self.index = self.root/"target-index.bin"
        self.index.write_bytes(b"".join(sha256(v.tobytes()).digest() for v in self.frames))
        for shard, start in enumerate(range(0,self.n,16)):
            (self.root/f"targets-{shard:03d}.rgb").write_bytes(self.frames[start:start+16].tobytes())
        self.manifest = dict(version=1, format=stream.FORMAT, geometry_sha256=digest(self.root/"geometry.npz"),
                             target_index_sha256=digest(self.index))
        self.spec_path = self.root/"descriptor.json"
        self.spec = dict(version=2, backend=v1.BACKEND, seed=19, size=[self.w,self.h],
                         views=[dict(id=f"train-{i}",role="train") for i in range(self.n)],
                         sampler_order=np.random.default_rng(19).permutation(self.n).tolist(), protocol_sha256="c"*64)
        self.reseal()

    def reseal(self):
        self.spec["prepared_sha256"] = dump(self.root/"manifest.json", self.manifest)
        self.identity = dump(self.spec_path, self.spec)

    def opened(self):
        return stream.open_prepared(self.spec_path, self.identity, self.root)

    def args(self):
        return ["--descriptor",str(self.spec_path),"--descriptor-sha256",self.identity,"--prepared",str(self.root)]

    def cli(self, *more):
        with redirect_stderr(StringIO()), redirect_stdout(StringIO()) as out:
            code = stream.main(self.args()+list(more))
        return code, json.loads(out.getvalue()) if code == 0 else None

    def save_checkpoint(self, path, steps, identity=None):
        arrays = {field: np.zeros(shape, dtype=dtype) for field,(shape,dtype) in codec.layout(128).items()}
        arrays["ids"][:] = np.arange(128)
        arrays["parents"][:] = -1
        run = dict(policy=v1.POLICY,sampler_order=self.spec["sampler_order"],seed=self.spec["seed"],
                   next_id=128,edits=steps//120,rng=np.random.default_rng(19).bit_generator.state)
        codec.save(path,self.identity if identity is None else identity,steps,run,arrays)

    def test_order_and_float_parity_including_partial_shard(self):
        with self.opened() as (descriptor,arrays):
            targets = arrays["targets"]
            for idx in descriptor["sampler_order"]*2:
                frame = targets[idx]
                self.assertFalse(frame.flags.writeable)
                np.testing.assert_array_equal(frame.astype(np.float32)/np.float32(255),
                                              self.frames[idx].astype(np.float32)/np.float32(255))
                self.assertEqual(frame.tobytes(), self.frames[idx].tobytes())
            for invalid in (-1, self.n, True):
                with self.assertRaises(IndexError):
                    targets[invalid]
        with self.assertRaises(ValueError):
            targets[0]

    def test_validate_only_uses_no_mlx(self):
        code = """
from importlib.abc import MetaPathFinder
import sys
class DenyMLX(MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name == 'mlx' or name.startswith('mlx.'):
            raise AssertionError('unexpected MLX access')
sys.meta_path.insert(0,DenyMLX())
from mlx_gs.prepared_train_streamed import main
sys.exit(main(sys.argv[1:]))
"""
        for version, backend in ((2, v1.BACKEND), (3, keyfix_identity.BACKEND), (4, directional_identity.BACKEND)):
            self.spec.update(version=version, backend=backend)
            self.reseal()
            out = subprocess.run([sys.executable,"-c",code,*self.args(),"--validate-only"],
                                 capture_output=True,text=True,cwd=Path(__file__).resolve().parents[1],check=True)
            receipt = json.loads(out.stdout)
            self.assertEqual(receipt["identity"], v1.training_identity(self.spec, self.identity))
            if version in (3, 4):
                self.assertEqual(receipt["training_descriptor_sha256"], self.identity)
            else:
                self.assertNotIn("training_descriptor_sha256", receipt)

    def test_each_read_verified_after_validation_and_short_reads_rejected(self):
        with self.opened() as (_,arrays):
            store = arrays["targets"]
            store.validate_all()
            last = self.root/"targets-001.rgb"
            original = last.read_bytes()
            last.write_bytes(bytes([original[0]^1])+original[1:])
            np.testing.assert_array_equal(store[0],self.frames[0])
            with self.assertRaisesRegex(ValueError, "RGB target"):
                store[16]
            self.assertEqual(self.cli("--validate-only")[0],1)
            last.write_bytes(original[:-1])
            with self.assertRaisesRegex(ValueError,"shard length"):
                store[16]

    def test_manifest_index_and_geometry_require_authenticated_bytes(self):
        for name in ("manifest.json","geometry.npz","target-index.bin"):
            path=self.root/name
            original=path.read_bytes()
            path.write_bytes(original+b"x")
            with self.subTest(name=name):
                self.assertEqual(self.cli("--validate-only")[0],1)
            path.write_bytes(original)
        self.index.write_bytes(self.index.read_bytes()[:-32])
        self.manifest["target_index_sha256"]=digest(self.index)
        self.reseal()
        self.assertEqual(self.cli("--validate-only")[0],1)

    def test_reject_symlink_and_missing_target_before_training(self):
        path=self.root/"targets-001.rgb"
        backup=self.root/"old"
        path.rename(backup)
        for link in (False,True):
            if link:
                path.symlink_to(backup)
            with self.subTest(is_symlink=link):
                with patch.object(v1,"train",side_effect=AssertionError("training started")):
                    code,_=self.cli("--out",str(self.root/"new"),"--steps","1")
                    self.assertEqual(code,1)
                    self.assertFalse((self.root/"new").exists())

    def test_reject_unsupported_archive_and_geometry(self):
        bad=np.copy(self.geometry["W2C"])
        bad[0,0,0]=0.
        for label,writer,items in [
            ("compressed",np.savez_compressed,self.geometry),
            ("extra array",np.savez,dict(self.geometry,targets=self.frames)),
            ("wrong dtype",np.savez,dict(self.geometry,means=self.geometry["means"].astype(np.float64))),
            ("invalid camera",np.savez,dict(self.geometry,W2C=bad))]:
            with self.subTest(label=label):
                writer(self.root/"geometry.npz",**items)
                self.manifest["geometry_sha256"]=digest(self.root/"geometry.npz")
                self.reseal()
                self.assertEqual(self.cli("--validate-only")[0],1)

    def test_resume_identity_and_normal_preview_provenance(self):
        saved=self.root/"resume.splat"
        self.save_checkpoint(saved,119)
        resume=["--resume",str(saved),"--resume-sha256",digest(saved)]
        code,receipt=self.cli("--validate-only",*resume)
        self.assertEqual(code,0)
        self.assertEqual(receipt["start_step"],119)
        self.assertEqual(receipt["prepared_sha256"],self.spec["prepared_sha256"])
        with self.opened() as (d,a):
            preview=v1.preview_descriptor(d,self.identity,digest(saved),a,16)
            self.assertEqual(preview["provenance"]["prepared_sha256"],d["prepared_sha256"])
            self.assertEqual(preview["identity"],self.identity)
        self.spec["sampler_order"].reverse()
        self.reseal()
        self.assertEqual(self.cli("--validate-only",*resume)[0],1)

    def test_failure_on_consumed_frame_prevents_publication(self):
        output=self.root/"output"
        path=self.root/"targets-000.rgb"
        with path.open("r+b") as fh:
            fh.write(bytes([self.frames[0,0,0,0].item()^1]))
        def simulated_train(descriptor,identity,arrays,steps,resume):
            arrays["targets"][0]
            self.fail("mutated target reached the trainer")
        with patch.object(v1,"train",side_effect=simulated_train), patch.object(v1,"publish") as publish:
            self.assertEqual(self.cli("--out",str(output),"--steps","1")[0],1)
            publish.assert_not_called()
        self.assertFalse(output.exists())


    def test_backend_version_pairs_are_exact(self):
        for version, backend in ((1,v1.BACKEND), (2,keyfix_identity.BACKEND),
                                 (3,v1.BACKEND), (3,"unknown"), (3.0,keyfix_identity.BACKEND),
                                 (3,directional_identity.BACKEND), (4,keyfix_identity.BACKEND),
                                 (4,v1.BACKEND), (4.0,directional_identity.BACKEND)):
            with self.subTest(version=version, backend=backend):
                self.spec.update(version=version, backend=backend)
                self.reseal()
                self.assertEqual(self.cli("--validate-only")[0], 1)

    def test_corrected_resume_rejects_legacy_and_other_descriptor(self):
        legacy = self.root/"legacy.splat"
        original = dict(self.spec)
        self.save_checkpoint(legacy, 119)
        self.spec.update(version=3, backend=keyfix_identity.BACKEND)
        self.reseal()
        keyfix = self.root/"keyfix.splat"
        bound = keyfix_identity.checkpoint_identity(self.identity)
        self.save_checkpoint(keyfix, 119, bound)
        def validate(path):
            return self.cli("--validate-only", "--resume", str(path), "--resume-sha256", digest(path))[0]
        self.assertEqual(validate(legacy), 1)
        self.assertEqual(validate(keyfix), 0)
        raw_identity = self.root/"bare-descriptor-digest.splat"
        self.save_checkpoint(raw_identity, 119, self.identity)
        self.assertEqual(validate(raw_identity), 1)
        # Equivalent parsed descriptor, different authenticated bytes and a different checkpoint identity.
        self.spec_path.write_bytes(self.spec_path.read_bytes() + b"\n")
        self.identity = digest(self.spec_path)
        self.assertEqual(validate(keyfix), 1)
        self.spec["sampler_order"] = list(reversed(self.spec["sampler_order"]))
        self.reseal()
        self.assertEqual(validate(keyfix), 1)
        self.spec = original
        self.reseal()
        self.assertEqual(validate(keyfix), 1)
        self.assertEqual(validate(legacy), 0)

    def test_directional_checkpoint_and_preview_are_backend_bound(self):
        self.spec.update(version=3, backend=keyfix_identity.BACKEND)
        self.reseal()
        old_descriptor = dict(self.spec)
        old_path = self.root / "keyfix.splat"
        self.save_checkpoint(old_path, 119, keyfix_identity.checkpoint_identity(self.identity))

        self.spec.update(version=4, backend=directional_identity.BACKEND)
        self.reseal()
        bound = directional_identity.checkpoint_identity(self.identity)
        saved = self.root / "directional.splat"
        self.save_checkpoint(saved, 119, bound)

        def validate(path):
            return self.cli("--validate-only", "--resume", str(path), "--resume-sha256", digest(path))

        code, receipt = validate(saved)
        self.assertEqual(code, 0)
        self.assertEqual(receipt["start_step"], 119)
        self.assertEqual(receipt["training_descriptor_sha256"], self.identity)
        self.assertEqual(receipt["identity"], bound)
        self.assertEqual(validate(old_path)[0], 1)
        with self.opened() as (descriptor, arrays):
            spec = v1.preview_descriptor(descriptor, bound, digest(saved), arrays, 16)
        self.assertEqual((spec["version"], spec["renderer"]), (2, v1.preview.KEYFIX_RENDERER))
        spec_path = self.root / "preview.json"
        _, header, _ = v1.preview.load_preview(spec_path, dump(spec_path, spec), saved)
        self.assertEqual(header["identity"], bound)
        with self.assertRaisesRegex(ValueError, "Corrected training checkpoint"):
            v1.preview.validate_descriptor(dict(spec, version=1, renderer=v1.preview.RENDERER))
        with self.assertRaisesRegex(ValueError, "Wrong checkpoint identity"):
            v1.preview.validate_descriptor(dict(spec, identity=directional_identity.BACKEND + ":bad"))
        self.spec = old_descriptor
        self.reseal()
        self.assertEqual(validate(saved)[0], 1)
        self.assertEqual(validate(old_path)[0], 0)

    def test_corrected_publication_and_preview_downgrade_rejection(self):
        self.spec.update(version=3, backend=keyfix_identity.BACKEND)
        self.reseal()
        bound = keyfix_identity.checkpoint_identity(self.identity)
        saved = self.root/"saved.splat"
        self.save_checkpoint(saved, 119, bound)
        sample = np.zeros((self.h,self.w,3), dtype=np.float32)
        session = SimpleNamespace(save=lambda output: output.write_bytes(saved.read_bytes()))
        output = self.root/"published"
        with (patch.object(v1, "train", return_value=(session, {"step":119,"population":128})) as train,
              patch.object(v1.preview, "render_frame", return_value=(sample, {"interactions":10})) as render):
            code, receipt = self.cli("--out",str(output),"--steps","119","--preview-camera","train-16")
        self.assertEqual(code, 0)
        self.assertEqual(train.call_args.args[1], bound)
        self.assertEqual(render.call_args.args[0]["renderer"], v1.preview.KEYFIX_RENDERER)
        self.assertEqual(receipt["training_descriptor_sha256"], self.identity)
        self.assertEqual(receipt["identity"], bound)
        spec, header, _ = v1.preview.load_preview(output/"preview.json",receipt["preview_descriptor_sha256"],output/"model.splat")
        self.assertEqual((spec["version"],spec["renderer"]), (2,v1.preview.KEYFIX_RENDERER))
        self.assertEqual(spec["identity"], header["identity"])
        self.assertEqual(header["identity"], bound)
        self.assertEqual(spec["camera"]["id"], "train-16")
        forged = dict(spec, version=1, renderer=v1.preview.RENDERER)
        forged_path = self.root/"forged.json"
        with self.assertRaisesRegex(ValueError, "Corrected training checkpoint"):
            v1.preview.load_preview(forged_path,dump(forged_path,forged),output/"model.splat")
        with self.assertRaises(ValueError):
            v1.preview.validate_descriptor(dict(spec, identity=keyfix_identity.BACKEND + ":bad"))
        # The established explicit corrected preview for older unprefixed checkpoints remains valid.
        legacy = self.root/"ordinary.splat"
        legacy_identity = "e" * 64
        self.save_checkpoint(legacy,119,legacy_identity)
        upgrade = dict(spec,identity=legacy_identity,checkpoint_sha256=digest(legacy))
        v1.preview.load_preview(forged_path,dump(forged_path,upgrade),legacy)

    def test_backend_routes_the_training_session_and_depth_guard_together(self):
        for version, identity, module_name, cls in (
            (3, keyfix_identity, "deterministic_shape_keyfix", "KeyfixShapeSession"),
            (4, directional_identity, "deterministic_shape_directional", "DirectionalShapeSession"),
        ):
            session_type = object()
            module = SimpleNamespace(**{cls: session_type})
            self.spec.update(version=version, backend=identity.BACKEND)
            self.reseal()
            bound = identity.checkpoint_identity(self.identity)
            with (patch.dict(sys.modules, {"mlx_gs.training." + module_name: module}),
                  patch.object(v1.platform, "system", return_value="Darwin"),
                  patch.object(v1.platform, "machine", return_value="arm64"),
                  patch.object(v1, "train_with_session", return_value=("session", "metrics")) as loop):
                self.assertEqual(v1.train(self.spec, bound, {}, 1, None), ("session", "metrics"))
                loop.assert_called_once_with(self.spec, bound, {}, 1, None, session_type, v1.preview.KEYFIX_RENDERER)


if __name__ == "__main__":
    unittest.main()
