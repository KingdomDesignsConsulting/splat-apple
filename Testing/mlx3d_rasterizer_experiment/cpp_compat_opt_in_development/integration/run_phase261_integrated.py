"""Measure the interaction between target caching and SH0 population edits."""
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import ROOT, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase192_training import digest_arrays
from run_phase200_training import live_guard, state_arrays
from run_phase201_foundation import synthetic
from run_phase231_foundation import campaign, frame_identity, real, scene_job
from run_phase256_practical import exact_state, state

CELLS = ("fixed-frozen", "fixed-cache", "dynamic-frozen", "dynamic-cache")
PHASES = ("261", "262", "263", "264")
CACHE_LIMIT = 48 * 2**20
SOURCES = (
    "run_phase231_foundation.py", "run_phase256_practical.py", "run_phase236_target_loss.py",
    "../../../../mlx_gs/training/practical_session.py",
    "../../../../mlx_gs/training/practical_checkpoint.py",
    "../../../../mlx_gs/training/cached_target_loss.py",
)


def job_matrix(stage, options):
    if stage == "263":
        return [dict(stage=stage, kind="contract", workload="synthetic", density="128x48x36",
                     mode="dynamic-cache", block=0, seed=26301, gpu_ceiling=35,
                     n=128, w=48, h=36, footprint=.06)]
    result = []
    for scene in options.scenes:
        for block in range(options.blocks):
            shift = (block + (scene == "bonsai") * 2) % len(CELLS)
            order = CELLS[shift:] + CELLS[:shift]
            if block % 2:
                order = order[::-1]
            if options.order:
                order = tuple(options.order)
            for position, mode in enumerate(order):
                knobs = dict(position=position, sh_degree=options.sh_degree,
                             interval=options.interval, growth=options.growth,
                             max_points=options.max_points, eval_every=options.eval_every,
                             checkpoint_every=options.checkpoint_every)
                if scene == "synthetic":
                    job = dict(stage=stage, kind="synthetic", workload=scene, mode=mode, block=block,
                               density=f"{options.points}x{options.width}x{options.height}", footprint=.035,
                               gpu_ceiling=35, n=options.points, w=options.width, h=options.height,
                               steps=options.steps, views=4)
                else:
                    job = scene_job(stage, scene, mode, block, options.points, options.width,
                                    options.height, options.views, options.steps)
                seed = options.seed if options.seed is not None else (20402 if scene == "bonsai" else 20401)
                result.append(dict(job, seed=seed + block, **knobs))
    return result


def validate_job(job):
    if job["stage"] not in PHASES or job["mode"] not in CELLS or job["gpu_ceiling"] != 35:
        raise ValueError("Invalid phase, cell or GPU ceiling")
    if not (1 <= job["n"] <= 50000 and 1 <= job["w"] <= 1024 and 1 <= job["h"] <= 1024):
        raise ValueError("Population or resolution outside phase limits")
    if job["kind"] == "contract":
        if job["stage"] != "263":
            raise ValueError("Unexpected contract")
        return
    if (job["kind"] not in ("real", "synthetic") or job["sh_degree"] != 0
            or not 1 <= job["steps"] <= 4000 or not 1 <= job["eval_every"] <= job["steps"]
            or not 0 <= job["checkpoint_every"] <= job["steps"]
            or not job["n"] <= job["max_points"] <= 50000):
        raise ValueError("Unsupported benchmark configuration")
    if job["kind"] == "real" and frame_identity(job["workload"], job["views"])[0] != job["asset_sha"]:
        raise ValueError("Scene changed after matrix construction")


def configured_cache(limit=CACHE_LIMIT):
    from mlx_gs.training.cached_target_loss import TargetLossCache

    class MeasuredCache(TargetLossCache):
        def __init__(self, maximum):
            super().__init__(maximum)
            self.hits = self.misses = self.evictions = self.peak = 0

        def prepare(self, target):
            key = id(target)
            hit = key in self.moments
            old_count = len(self.moments)
            result = super().prepare(target)
            self.hits += int(hit)
            self.misses += int(not hit)
            self.evictions += old_count + int(not hit) - len(self.moments)
            self.peak = max(self.peak, self.bytes)
            return result

        def metrics(self):
            return dict(hits=self.hits, misses=self.misses, evictions=self.evictions,
                        retained_bytes=self.bytes, peak_bytes=self.peak, cap_bytes=self.max_bytes)

    return MeasuredCache(limit)


def quality(mx, np, session, cameras, targets, groups):
    from mlx_gs.training.bounded_tiles import render
    from mlx_gs.training.losses import ssim

    observations = []
    for camera, target in zip(cameras, targets):
        image = render(session.params, camera)
        mse = mx.mean(mx.square(image - target))
        similarity = ssim(image[None], target[None])
        mx.eval(mse, similarity)
        observations.append((-10 * np.log10(max(float(mse.item()), 1e-10)), float(similarity.item())))
    return {name: dict(zip(("psnr", "ssim"), map(float, np.mean([observations[index] for index in rows], axis=0))))
            for name, rows in groups.items()}


def run_trial(mx, np, job):
    from mlx_gs.training import adaptive_session
    from mlx_gs.training.bounded_tiles import render
    from mlx_gs.training.practical_session import PopulationPolicy, PracticalSession

    if job["kind"] == "real":
        params, cameras, targets, asset = real(mx, np, dict(job, mode=job["initializer"]))
    else:
        params, cameras, _, _ = synthetic(mx, np, job)
        targets = [mx.full((job["h"], job["w"], 3), value, dtype=mx.float32)
                   for value in np.linspace(.15, .3, len(cameras))]
        asset = None
    for target in targets:
        mx.eval(target)
    held = tuple(i for i in range(len(cameras)) if i % 4 == 3)
    if not held:
        held = (len(cameras) - 1,)
    train = tuple(i for i in range(len(cameras)) if i not in held)
    groups = {"train": train, "held": held}
    identity = digest_arrays(np, [*params.values(), *targets, *[camera.W2C for camera in cameras]])
    initial_rgb = digest_arrays(np, [render(params, camera) for camera in cameras])
    dynamic = job["mode"].startswith("dynamic")
    cached = job["mode"].endswith("cache")
    policy = PopulationPolicy(interval=job["interval"], growth=job["growth"] if dynamic else 0,
                              min_points=min(128, job["n"]), max_points=job["max_points"])
    # Use the same sampler and state schema in both population cells.
    session = PracticalSession(params, identity, policy, train, job["seed"])
    cache = configured_cache() if cached else None
    objective = cache if cache is not None else adaptive_session.loss_for
    initial = quality(mx, np, session, cameras, targets, groups)
    steps, events, curve, recoveries = [], [], [], []
    live_guard()
    start = perf_counter()
    with TemporaryDirectory(prefix="splat-training-recovery-") as scratch, patch.object(adaptive_session, "loss_for", objective):
        for step in range(1, job["steps"] + 1):
            view = session.next_view()
            tick = perf_counter()
            loss, _, _ = session.step(targets[view], cameras[view])
            steps.append(dict(step=step, view=view, ms=(perf_counter()-tick)*1000,
                              loss=float(loss.item()), population=len(session.ids), memory=memory(mx)))
            if session.last_edit and session.last_edit["step"] == step:
                events.append(session.last_edit)
            if job["checkpoint_every"] and step % job["checkpoint_every"] == 0:
                path = Path(scratch) / f"{step}.splat"
                tick = perf_counter()
                session.save(path)
                saved_ms = (perf_counter()-tick)*1000
                tick = perf_counter()
                restored = PracticalSession.load(path, identity)
                exact_state(mx, np, session, restored)
                recoveries.append(dict(step=step, size=path.stat().st_size, sha256=digest(path),
                                       saved_ms=saved_ms, restored_ms=(perf_counter()-tick)*1000))
                session = restored
            if step % job["eval_every"] == 0 or step == job["steps"]:
                live_guard()
                observed_ms = (perf_counter() - start) * 1000
                curve.append(dict(step=step, observed_ms=observed_ms,
                                  quality=quality(mx, np, session, cameras, targets, groups)))
    return dict(initial=initial, final=curve[-1]["quality"], curve=curve, steps=steps,
                events=events, recoveries=recoveries, elapsed_ms=(perf_counter()-start)*1000,
                identity=identity, initial_rgb_sha=initial_rgb, asset=asset, views=groups,
                state_sha=digest_arrays(np,state(session)), cache=cache.metrics() if cache else None)


def qualify(mx, np, job):
    from mlx_gs.training import adaptive_session
    from mlx_gs.training.practical_session import PopulationPolicy, PracticalSession
    from run_phase236_target_loss import contract
    from run_phase256_practical import InjectedError, reject

    image_contract = contract(mx, np)
    params, cameras, _, _ = synthetic(mx, np, job)
    rng = np.random.default_rng(job["seed"])
    targets = [mx.array(rng.uniform(0, .4, (job["h"], job["w"], 3)).astype(np.float32)) for _ in range(3)]
    policy = PopulationPolicy(growth=0, min_points=100)
    sessions = [PracticalSession(params, "phase263-contract", policy, [0,1,2], job["seed"]) for _ in range(2)]
    frozen = adaptive_session.loss_for
    cache = configured_cache(6 * targets[0].nbytes)
    maximums = {}
    for iteration in range(6):
        for session, objective in zip(sessions, (frozen, cache)):
            with patch.object(adaptive_session, "loss_for", objective):
                index = session.next_view()
                values = session.step(targets[index], cameras[index])
            if session is sessions[0]:
                baseline = values
            else:
                np.testing.assert_allclose(np.asarray(values[0]), np.asarray(baseline[0]), atol=5e-7, rtol=2e-6)
                np.testing.assert_allclose(np.asarray(values[1]), np.asarray(baseline[1]), atol=8e-6, rtol=3e-4)
                for name in values[2]:
                    a,b = map(np.asarray, (baseline[2][name], values[2][name]))
                    np.testing.assert_allclose(a,b,atol=8e-6,rtol=3e-4)
                    maximums[name] = max(maximums.get(name,0), float(np.max(np.abs(a-b))))
        for a,b in zip(state(sessions[0]),state(sessions[1])):
            np.testing.assert_allclose(np.asarray(a),np.asarray(b),atol=8e-6,rtol=3e-4)
        for session in sessions:
            session.apply_edit([],[],[])
            before = digest_arrays(np,state(session))
            try:
                session.apply_edit([1],[3],[5],validate=reject)
            except InjectedError:
                assert digest_arrays(np,state(session)) == before
            else:
                raise AssertionError("Injected edit was not rejected")
            if iteration in (0,2,4):
                session.apply_edit([1],[3],[5])
    with TemporaryDirectory(prefix="splat-cache-contract-") as scratch:
        path = Path(scratch) / "resume.splat"
        session = sessions[1]
        session.save(path)
        reopened = PracticalSession.load(path, session.identity)
        exact_state(mx,np,session,reopened)
        fresh = configured_cache()
        outputs = []
        for item, objective in ((session,cache),(reopened,fresh)):
            with patch.object(adaptive_session,"loss_for",objective):
                index = item.next_view()
                outputs.append(item.step(targets[index],cameras[index]))
        np.testing.assert_array_equal(np.asarray(outputs[0][1]),np.asarray(outputs[1][1]))
        next_delta = 0.0
        for a,b in zip(state(session),state(reopened)):
            a,b = np.asarray(a),np.asarray(b)
            np.testing.assert_allclose(a,b,atol=8e-6,rtol=3e-4)
            next_delta = max(next_delta,float(np.max(np.abs(a.astype(float)-b.astype(float)))))
    assert cache.evictions > 0 and cache.peak <= cache.max_bytes
    return dict(gradient_max_abs=maximums,image_contract=image_contract,edit_events=session.edits,
                exact_stored_state=True,next_rgb_exact=True,next_state_max_abs=next_delta,
                cache=cache.metrics(),fresh_cache=fresh.metrics(),state_sha=digest_arrays(np,state(session)))


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    validate_job(job)
    sys.path.insert(0, str(ROOT))
    import mlx.core as mx
    import numpy as np
    mx.set_cache_limit(6 * 2**30)
    result = qualify(mx, np, job) if job["kind"] == "contract" else run_trial(mx, np, job)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums={k: result[k] for k in ("state_sha","initial_rgb_sha") if k in result}))
    return 0


def summarize(rows, stage, factory):
    summary, starts = [], {}
    for row in indexed(rows, factory(stage)).values():
        job, result = row["job"], row["result"]
        if job["kind"] == "contract":
            summary.append(dict(job=job, result=result))
            continue
        key = job["workload"], job["block"]
        identity = result["identity"], result["initial_rgb_sha"]
        if starts.setdefault(key, identity) != identity:
            raise ValueError("Matched inputs or initial RGB differ")
        summary.append(dict(job=job, elapsed_ms=result["elapsed_ms"], initial=result["initial"],
                            final=result["final"], curve=result["curve"], cache=result["cache"],
                            events=result["events"], recovery=result["recoveries"],
                            first_ms=result["steps"][0]["ms"],
                            warm_ms=median(s["ms"] for s in result["steps"][min(2,len(result["steps"])-1):]),
                            peak=max(s["memory"]["peak"] for s in result["steps"])))
    return summary


def main():
    cli = parser()
    cli.add_argument("--stage", choices=PHASES, default="262")
    cli.add_argument("--scenes", nargs="+", choices=("fern","bonsai","synthetic"), default=("fern","bonsai"))
    cli.add_argument("--blocks", type=int, choices=range(1,5), default=2)
    cli.add_argument("--order", nargs=4, choices=CELLS)
    for name, value in (("points",4096),("width",256),("height",192),("views",20),("steps",600),
                        ("sh-degree",0),("interval",120),("growth",128),("max-points",6144),
                        ("eval-every",60),("checkpoint-every",0)):
        cli.add_argument("--"+name,type=int,default=value)
    cli.add_argument("--seed", type=int)
    cli.add_argument("--describe", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.order and set(args.order) != set(CELLS):
        cli.error("--order must contain each cell once")
    if len(set(args.scenes)) != len(args.scenes):
        cli.error("--scenes must not repeat a dataset")
    def factory(stage):
        jobs = job_matrix(stage, args)
        for job in jobs:
            validate_job(job)
        return jobs
    if args.describe:
        print(json.dumps(factory(args.stage), indent=2))
        return 0
    return campaign(args, args.stage, Path(__file__).name, factory,
                    lambda rows,stage: summarize(rows, stage, factory), SOURCES)


if __name__ == "__main__":
    sys.exit(main())
