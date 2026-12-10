"""Test-only observation of the actual directional first update in an admitted child."""
from hashlib import sha256
from json import dumps
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from mlx_gs import prepared_train as prepared
from mlx_gs import prepared_train_streamed as streamed
from mlx_gs.training import directional_mean, keyfix_identity, practical_checkpoint as codec
from mlx_gs.training.deterministic_shape_directional import DirectionalShapeSession
from mlx_gs.training.deterministic_shape_keyfix import KeyfixShapeSession


def require(condition, message):
    if not condition:
        raise ValueError(message)


def array_sha(value):
    return sha256(np.asarray(value).tobytes()).hexdigest()


def first_step(descriptor, raw, storage, output, *, spec, expected_row, expected_camera, expected_parameters):
    captures, worklists, inspected_masks, proof = [], [], [], {}
    real_train = prepared.train_with_session
    real_pullback = directional_mean.pullback
    real_worklist = directional_mean._selected_worklist
    real_eligibility = directional_mean.eligibility

    def record_pullback(*args, **kwargs):
        result = real_pullback(*args, **kwargs)
        # Leave the VJP graph alone. Realize the captured arrays only after step returns.
        captures.append(result)
        return result

    def record_worklist(*args, **kwargs):
        result = real_worklist(*args, **kwargs)
        worklists.append((len(result[0]), int(result[3])))
        return result

    def record_eligibility(*args, **kwargs):
        result = real_eligibility(*args, **kwargs)
        inspected_masks.append(result)
        return result

    def observe_train(descriptor, identity, arrays, steps, resume, session_class, renderer):
        require(descriptor == spec and steps == 1 and resume is None and session_class is DirectionalShapeSession,
                "Did not reach the normal fresh directional training entry point")

        def ordinary_control(session):
            # Literal workers remain untouched. Both no-gate controls start fresh.
            width, height = spec["size"]
            fx, fy, cx, cy = map(float, arrays["intrinsics"][1])
            camera = SimpleNamespace(W=width, H=height, W2C=mx.array(arrays["W2C"][1]), fx=fx, fy=fy, cx=cx, cy=cy)
            target = mx.array(arrays["targets"][1].astype(np.float32) / np.float32(255))
            control = KeyfixShapeSession(dict(session.params), keyfix_identity.checkpoint_identity(raw),
                                         session.policy, session.sampler_order, session.seed)
            directional = DirectionalShapeSession(dict(session.params), identity, session.policy, session.sampler_order, session.seed)
            base_loss, base_frame, base_gradient = control.step(target,camera)
            loss, frame, gradient = directional.step(target,camera)
            require(len(inspected_masks) == 1 and not np.any(np.asarray(inspected_masks[0])) and not captures and not worklists and
                    np.asarray(loss).tobytes() == np.asarray(base_loss).tobytes() and
                    np.asarray(frame).tobytes() == np.asarray(base_frame).tobytes() and
                    all(np.asarray(gradient[name]).tobytes() == np.asarray(base_gradient[name]).tobytes() for name in codec.FIELDS) and
                    mx.get_active_memory()+mx.get_cache_memory() <= prepared.MEMORY_LIMIT,
                    "Ordinary native directional route did not take the exact zero-selection bypass")
            inspected_masks.clear()
            proof.update(ordinary_camera_id=spec["views"][1]["id"], ordinary_native_selected_rows=0,
                         ordinary_directional_worklist_calls=0, ordinary_gradients_forward_and_loss_exact=True)

        class ObservedStep(session_class):
            def step(self, target, camera):
                require(self.steps == 0 and self.next_view() == 0 and self.edits == 0 and
                        np.array_equal(self.ids, np.arange(4096)) and (self.parents == -1).all() and
                        {name: array_sha(self.params[name]) for name in codec.FIELDS} == expected_parameters and
                        all(name not in optimizer.state for name,optimizer in self.optimizers.items()),
                        "Fresh optimizer state or supplied parameter arrays differ")
                initial = np.asarray(self.params["means"]).copy()
                ordinary_control(self)
                baseline = KeyfixShapeSession(dict(self.params), keyfix_identity.checkpoint_identity(raw),
                                              self.policy, self.sampler_order, self.seed)
                base_loss, base_frame, base_gradient = baseline.step(target, camera)
                require(not captures and mx.get_active_memory()+mx.get_cache_memory() <= prepared.MEMORY_LIMIT,
                        "Baseline unexpectedly took directional path or exceeded allocator ceiling")
                loss, image, gradient = super().step(target, camera)
                require(len(captures) == len(worklists) == len(inspected_masks) == 1 and
                        worklists[0][0] == 1 and worklists[0][1] > 0,
                        "Expected one actual selected directional lane in the fresh update")
                selected, direct = map(np.asarray, captures[0])
                expected_shape = initial.shape
                require(selected.shape == (len(initial),) and selected.dtype == np.bool_ and
                        np.flatnonzero(selected).tolist() == [expected_row] and
                        np.array_equal(selected,np.asarray(inspected_masks[0])) and
                        direct.shape == expected_shape and direct.dtype == np.float32 and np.isfinite(direct).all(),
                        "Active directional selection or direct result differs")
                actual = np.asarray(gradient["means"])
                control = np.asarray(base_gradient["means"])
                after = np.asarray(self.params["means"])
                require(actual.shape == expected_shape and actual.dtype == np.float32 and
                        actual[expected_row].tobytes() == direct[expected_row].tobytes() and
                        after[expected_row].tobytes() != initial[expected_row].tobytes() and self.steps == 1,
                        "Observed directional row did not drive the applied world-mean update")
                require(actual[~selected].tobytes() == control[~selected].tobytes() and
                        all(np.asarray(gradient[name]).tobytes() == np.asarray(base_gradient[name]).tobytes()
                            for name in codec.FIELDS if name != "means") and
                        np.asarray(image).tobytes() == np.asarray(base_frame).tobytes() and
                        np.asarray(loss).tobytes() == np.asarray(base_loss).tobytes(),
                        "The directional path changed the corrected control outside the selected world-mean row")
                proof.update(native_mask_sha256=array_sha(selected), selected_rows=np.flatnonzero(selected).tolist(),
                             selected_interactions=worklists[0][0], directional_tile_visits=worklists[0][1],
                             selected_mean_gradient=actual[expected_row].tolist(), direct_row_sha256=array_sha(direct[expected_row]),
                             selected_gradient_changed_vs_v3=actual[expected_row].tobytes()!=control[expected_row].tobytes(),
                             chosen_parameters_before=initial[expected_row].tolist(), chosen_parameters_after=after[expected_row].tolist(),
                             unselected_means_exact=True, other_gradients_exact=True, forward_and_loss_exact=True,
                             applied_selected_row_bits_sha256=array_sha(after[expected_row]),
                             selected_mean_moment_sha256=array_sha(self.optimizers["means"].state["means"]["m"][expected_row]),
                             training_rgb_sha256=array_sha(image), peak_mlx_bytes=mx.get_peak_memory())
                return loss, image, gradient

        return real_train(descriptor, identity, arrays, steps, resume, ObservedStep, renderer)

    argv = ["--descriptor",str(descriptor),"--descriptor-sha256",raw,"--prepared",str(storage),
            "--out",str(output),"--steps","1","--preview-camera",expected_camera]
    with (patch.object(prepared,"train_with_session",observe_train),
          patch.object(directional_mean,"pullback",record_pullback),
          patch.object(directional_mean,"eligibility",record_eligibility),
          patch.object(directional_mean,"_selected_worklist",record_worklist)):
        status = streamed.main(argv)
    require(status == 0 and proof, "Instrumented first-step CLI did not publish")
    # The ordinary corrected v3 identity also rejects the candidate checkpoint.
    legacy = dict(spec, version=3, backend=keyfix_identity.BACKEND)
    legacy_sha = sha256((dumps(legacy,sort_keys=True,separators=(",",":"))+"\n").encode()).hexdigest()
    model = output / "model.splat"
    digest = sha256(model.read_bytes()).hexdigest()
    with TemporaryDirectory(prefix="phase369-v3-negative-") as folder:
        try:
            prepared.load_resume(model,digest,legacy,legacy_sha,Path(folder)/"resume.splat")
        except ValueError as error:
            require("identity" in str(error).lower(), "Earlier corrected backend failed for an unrelated reason")
        else:
            raise ValueError("Earlier corrected backend accepted directional checkpoint")
    proof["candidate_rejected_by_v3"] = True
    return proof
