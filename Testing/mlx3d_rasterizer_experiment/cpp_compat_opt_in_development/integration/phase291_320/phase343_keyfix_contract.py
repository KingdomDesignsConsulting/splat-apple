"""Independent fixed-list 3D references and guarded numerical contracts for the corrected trainer."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mlx_gs.training import gradient_reference as oracle
from mlx_gs.training import practical_checkpoint as codec
from mlx_gs.training.keyfix_identity import BACKEND, checkpoint_identity


def fixture(case):
    """Specify true per-tile order independently of either training planner."""
    if case not in ("ordinary", "even-spill", "odd-wrap"):
        raise ValueError("Unknown Phase 343 fixture")
    near, far = 1.0, (8.0 if case == "ordinary" else 40.0)
    if case == "odd-wrap":
        depths = np.array([far, near])
        centers = np.array([[23.9, 8.05], [24.27, 8.18]])
        offsets = [0, 0, 2]
    else:
        depths = np.array([near, far])
        centers = np.array([[24.27, 8.18], [8.15, 8.22]])
        offsets = [0, 1, 2]
    means = np.column_stack([centers * depths[:, None] / 16., depths])
    scales = np.log(depths[:, None] * np.array([[.041, .062, .029], [.075, .032, .041]]))
    quats = [[1., .1, -.3, .12], [.8, -.19, .28, .23]]
    values = [means, scales, quats, [[.14], [-.19]], [[[.9, -.4, .2]], [[-.6, .9, .4]]]]
    params = {f: np.asarray(v, dtype=np.float32) for f, v in zip(codec.FIELDS, values, strict=True)}
    return params, np.array([1, 0], np.int32), np.array(offsets, np.int32)


def oracle_case(case):
    params, ids, offsets = fixture(case)
    camera = np.eye(4)
    intrinsic = (16., 16., 0., 0.)
    def frame(values):
        projected = oracle.project(values, camera, intrinsic)
        return oracle.render((*projected, np.zeros(3)), ids, offsets, 16, 32, 16)
    values = [params[f].astype(float) for f in codec.FIELDS]
    projected = oracle.project(values, camera, intrinsic)
    center, conics = projected[:2]
    radius = np.ceil(3*np.sqrt(np.linalg.eigvalsh(np.linalg.inv(conics))[:, -1]))
    # Prove every row has exactly one tile footprint, with margin on the boundary.
    for tile in range(2):
        for row in ids[offsets[tile]:offsets[tile+1]]:
            assert int((center[row, 0]-radius[row])//16) == tile == int((center[row, 0]+radius[row])//16)
            assert 0 < center[row, 1]-radius[row] < center[row, 1]+radius[row] < 16
    signed = np.random.default_rng(343).uniform(-.13, .17, (16,32,3)).astype(np.float32)
    objective = lambda current: float(np.sum(frame(current)*signed))
    gradients = oracle.difference(objective, values, step=1e-5)
    refined = oracle.difference(objective, values, step=5e-6)
    for a,b in zip(gradients, refined, strict=True):
        np.testing.assert_allclose(a,b,atol=2e-7,rtol=2e-4)
        if np.max(np.abs(a)) <= 2e-5:
            raise ValueError("Oracle field too small to discriminate a missing gradient")
    return frame(values), gradients, signed


def gpu_camera(mx):
    return SimpleNamespace(W=32, H=16, W2C=mx.eye(4), fx=16., fy=16., cx=0., cy=0.)


def differential_contract(directory):
    """Run only from an admitted, isolated M4 worker."""
    from phase140_gpu_lease import require_inherited_lease
    require_inherited_lease()
    import mlx.core as mx
    from mlx_gs.training import deterministic_shape as legacy, deterministic_shape_keyfix as corrected
    from mlx_gs.training.differentiable import project
    from mlx_gs.training.bounded_tiles import tile_plan as v1_plan
    from mlx_gs.training.bounded_tiles_keyfix import tile_plan as v2_plan
    directory = Path(directory)
    directory.mkdir()
    reports = []
    for case in ("ordinary", "even-spill", "odd-wrap"):
        cpu, ids, offsets = fixture(case)
        ref, reference_gradients, signed = oracle_case(case)
        params = {k:mx.array(v) for k,v in cpu.items()}
        camera = gpu_camera(mx)
        means,_,radii,visible,depths,_ = project(params,camera)
        inputs = (means,radii,visible,depths,camera.H,camera.W)
        legacy_ids, legacy_offsets = v1_plan(*inputs)
        corrected_ids, corrected_offsets = v2_plan(*inputs)
        def vjp(renderer):
            def draw(*values):
                return renderer(dict(zip(codec.FIELDS, values, strict=True)), camera)
            (image,), grads = mx.vjp(draw, list(params.values()), [mx.array(signed)])
            mx.eval(image, *grads)
            return np.asarray(image), [np.asarray(g) for g in grads]
        old, old_grad = vjp(legacy.render)
        new, grad = vjp(corrected.render)
        repeated, repeated_grad = vjp(corrected.render)
        exact_render = new.tobytes()==old.tobytes()
        exact_gradient = [a.tobytes()==b.tobytes() for a,b in zip(grad,old_grad,strict=True)]
        compared = {f:oracle.compare(a,b,2e-5,2e-3)
                    for f,a,b in zip(codec.FIELDS,grad,reference_gradients,strict=True)}
        report = dict(fixture=case,legacy_ids=np.asarray(legacy_ids).tolist(),corrected_ids=np.asarray(corrected_ids).tolist(),
                      corrected_offsets=np.asarray(corrected_offsets).tolist(),reference_ids=ids.tolist(),reference_offsets=offsets.tolist(),
                      list_correct=bool(np.array_equal(ids,corrected_ids) and np.array_equal(offsets,corrected_offsets)),
                      legacy_plan_equal=bool(np.array_equal(ids,legacy_ids) and np.array_equal(offsets,legacy_offsets)),
                      legacy_rgb_exact=bool(exact_render),legacy_fields_exact=exact_gradient,
                      legacy_rgb_delta=float(np.max(np.abs(new-old))),rgb=oracle.compare(new,ref,2e-6,2e-6),
                      repeated_exact=bool(new.tobytes()==repeated.tobytes() and all(a.tobytes()==b.tobytes() for a,b in zip(grad,repeated_grad,strict=True))),
                      signed_vjp=compared)
        ordinary = case=="ordinary"
        report["passed"] = bool(report["list_correct"] and report["legacy_plan_equal"]==ordinary
                                and (exact_render and all(exact_gradient) if ordinary else report["legacy_rgb_delta"]>1e-4)
                                and report["rgb"]["passed"] and report["repeated_exact"]
                                and all(v["passed"] for v in compared.values()))
        capture = directory/f"{case}.npz"
        arrays = dict(v1_rgb=old, v2_rgb=new, repeat_rgb=repeated, signed=signed,
                      v1_ids=np.asarray(legacy_ids), v1_offsets=np.asarray(legacy_offsets),
                      v2_ids=np.asarray(corrected_ids), v2_offsets=np.asarray(corrected_offsets))
        for arm, derivatives in (("v1",old_grad),("v2",grad),("repeat",repeated_grad)):
            arrays.update({f"{arm}_{field}":value for field,value in zip(codec.FIELDS,derivatives,strict=True)})
        with capture.open("xb") as stream:
            np.savez(stream,**arrays)
        report["capture_sha256"] = sha256(capture.read_bytes()).hexdigest()
        reports.append(report)
    return dict(passed=all(r["passed"] for r in reports),fixtures=reports)


def edit_contract(directory):
    """Real step-120 transaction over changed membership, from a step-119 fork."""
    from phase140_gpu_lease import require_inherited_lease
    require_inherited_lease()
    import mlx.core as mx
    from mlx_gs.training.deterministic_shape_keyfix import KeyfixShapeSession
    from mlx_gs.training.practical_session import PopulationPolicy
    from mlx_gs.training.bounded_tiles import tile_plan as old_plan
    from mlx_gs.training.bounded_tiles_keyfix import tile_plan as new_plan
    from mlx_gs.training.differentiable import project
    from run_phase297_replay import resource

    directory = Path(directory)
    directory.mkdir()
    # A small synthetic trajectory keeps the actual 120-step schedule and policy
    # decisions. It has the same training order in both branches and two targets.
    params,_,_ = fixture("even-spill")
    camera = gpu_camera(mx)
    policy = PopulationPolicy(interval=120, growth=2, min_points=2, max_points=8,
                              prune_opacity=.02, split_scale=.075)
    targets = [mx.array(np.random.default_rng(seed).uniform(.02,.25,(16,32,3)).astype(np.float32))
               for seed in (34301,34302)]
    view_order = (1,0)
    descriptor = json.dumps(dict(
        version=2, backend=BACKEND, fixture="phase343-even-spill-v1", seed=34301,
        sampler=list(view_order), targets=[sha256(np.asarray(t).tobytes()).hexdigest() for t in targets],
        policy=vars(policy), parameters={k:sha256(v.tobytes()).hexdigest() for k,v in params.items()},
        camera=dict(w=32,h=16,fx=16,fy=16,cx=0,cy=0,w2c="identity")),sort_keys=True).encode()
    with (directory/"descriptor.json").open("xb") as stream:
        stream.write(descriptor)
    descriptor_sha = sha256(descriptor).hexdigest()
    identity = checkpoint_identity(descriptor_sha)
    live = KeyfixShapeSession({k:mx.array(v) for k,v in params.items()},identity,policy,view_order,34301)

    def membership(session):
        xy,_,radii,visible,z,_ = project(session.params,camera)
        old, old_offsets = old_plan(xy,radii,visible,z,16,32)
        new, new_offsets = new_plan(xy,radii,visible,z,16,32)
        return dict(changed=not np.array_equal(old,new),same_offsets=bool(np.array_equal(old_offsets,new_offsets)),
                    interactions=int(new.size),min_depth=float(mx.min(z).item()),max_depth=float(mx.max(z).item()))

    resources = [resource(mx)]
    start = membership(live)
    for step in range(1,120):
        index = live.next_view()
        if index != view_order[(step-1)%2]:
            raise ValueError("Unexpected training exposure")
        live.step(targets[index],camera)
        if step % 20 == 0:
            resources.append(resource(mx))
    pre = directory/"step119.private.splat"
    live.save(pre)
    restored = KeyfixShapeSession.load(pre,identity)
    cross_backend_rejected = False
    try:
        KeyfixShapeSession.load(pre,descriptor_sha)
    except ValueError:
        cross_backend_rejected = True
    pre_edit = membership(live)
    rows = []
    for step in (120,121):
        left_view,right_view = live.next_view(),restored.next_view()
        left = live.step(targets[left_view],camera)
        right = restored.step(targets[right_view],camera)
        checkpoints = []
        for label,session in (("live",live),("restored",restored)):
            path = directory/f"{label}-{step}.private.splat"
            session.save(path)
            header,_ = codec.load(path,identity)
            checkpoints.append(sha256(path.read_bytes()).hexdigest())
            if header["steps"]!=step:
                raise ValueError("Checkpoint step differs")
        rows.append(dict(step=step,view=left_view,views_match=left_view==right_view==view_order[(step-1)%2],
                         rgb_exact=np.asarray(left[1]).tobytes()==np.asarray(right[1]).tobytes(),
                         loss_exact=np.asarray(left[0]).tobytes()==np.asarray(right[0]).tobytes(),
                         gradients_exact=all(np.asarray(left[2][f]).tobytes()==np.asarray(right[2][f]).tobytes()
                                             for f in codec.FIELDS),
                         event_live=live.last_edit,event_restored=restored.last_edit,checkpoint_sha256=checkpoints,
                         checkpoint_exact=checkpoints[0]==checkpoints[1]))
    resources.append(resource(mx))
    event=rows[0]["event_live"]
    scheduled=bool(event and event["step"]==120 and event["cloned"]+event["split"]+event["pruned"]>0)
    return dict(passed=bool(start["changed"] and pre_edit["changed"] and start["same_offsets"]
                and pre_edit["same_offsets"] and scheduled and cross_backend_rejected and
                all(r["rgb_exact"] and r["loss_exact"] and r["checkpoint_exact"] and r["gradients_exact"]
                    and r["views_match"] and r["event_live"]==r["event_restored"] for r in rows)),
                backend=BACKEND,descriptor_sha256=descriptor_sha,identity=identity,
                step119_sha256=sha256(pre.read_bytes()).hexdigest(),original=start,before_edit=pre_edit,
                legacy_identity_rejected=cross_backend_rejected,scheduled_nonempty=scheduled,
                rows=rows,resources=resources)
