"""Phase 491. Route the guarded Room observer to the already imported entry points."""
from importlib import import_module
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_phase468_room_reconstruction as prior
from qualification_common import ROOT, digest, write_report
from run_phase297_replay import check

STAGE = "491"
MODULE = prior.MODULE.rsplit(".", 1)[0] + ".run_phase491_room"
CONTROL = "4638cb64eeca238a837f78494da6b3a08726a324aa1f597afc28d53c400d1e22"
SOURCES = (*prior.SOURCES, Path(__file__).name, "test_phase491_observer.py")
ROUTES = prior.ROUTES


def invoke(block, argv):
    """Use the module object once. Only the reference observer takes implicit argv."""
    check(type(block) is int and 0 <= block < len(ROUTES), "Unexpected observer route")
    route = ROUTES[block]
    entry = import_module(route)
    source = ROOT / (route.replace(".", "/") + ".py")
    check(Path(entry.__file__).resolve(strict=True) == source.resolve(strict=True), "Unexpected entry point")
    if block == 0:
        with patch.object(sys, "argv", [route, *argv]):
            result = entry.main()
        return 0 if result is None else result
    return entry.main(argv)


def observe(block, path, argv):
    fd = prior.lease.require_inherited_lease()
    check(0 <= block < 4 and not os.path.lexists(path), "Unexpected observer request")
    start, end = prior.room.SCHEDULE[block]
    hosts = [prior.host(start)]
    import mlx.core as mx
    from mlx_gs.training.deterministic_shape_directional import DirectionalShapeSession

    mx.set_cache_limit(prior.CACHE)
    original = DirectionalShapeSession.step
    samples = []

    def step(session, target, camera):
        result = original(session, target, camera)
        i = session.steps
        check(i == start + len(samples) + 1 and i <= end, "Unexpected Room update")
        samples.append(dict(step=i, **prior.memory(mx)))
        if i % 20 == 0 and i < end:
            hosts.append(prior.host(i))
        return result

    with patch.object(DirectionalShapeSession, "step", step):
        code = invoke(block, argv)
        if code != 0:
            raise SystemExit(code)
    hosts.append(prior.host(end))
    check(prior.lease.require_inherited_lease() == fd and len(samples) == end - start and
          mx.set_cache_limit(prior.CACHE) == prior.CACHE, "Room CLI resource configuration or exposure changed")
    write_report(path, dict(module=ROUTES[block], pid=os.getpid(), host=hosts, allocator=samples,
                            cache_limit_bytes=prior.CACHE, final_memory=prior.memory(mx)))


def main():
    check(digest(Path(prior.__file__)) == CONTROL, "Phase 468 control changed")
    original_campaign = prior.room.campaign
    original_child = prior.guarded_child

    def campaign(args, stage, script, jobs, summarize, sources):
        check(script == Path(prior.__file__).name, "Unexpected campaign source")
        return original_campaign(args, stage, Path(__file__).name, jobs, summarize, sources)

    def child(directory, name, fd, module, argv):
        result = original_child(directory, name, fd, module, argv)
        log = directory / f"{name}.stderr.log"
        check(digest(log) == result["stderr_sha256"] and b"RuntimeWarning" not in log.read_bytes(),
              "Observer warning or stderr mismatch")
        return result

    # Keep all Phase 468 admission, state, telemetry and cold-restart checks.
    with (patch.multiple(prior, STAGE=STAGE, MODULE=MODULE, SOURCES=SOURCES,
                         observe=observe, guarded_child=child),
          patch.object(prior.room, "campaign", campaign)):
        return prior.main()


if __name__ == "__main__":
    raise SystemExit(main())
