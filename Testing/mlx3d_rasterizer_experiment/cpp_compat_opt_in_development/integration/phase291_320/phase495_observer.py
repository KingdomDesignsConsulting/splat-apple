"""Room host check placement. Derive three scoped functions from immutable controls."""
from pathlib import Path
from unittest.mock import patch

import run_phase417_fixed_filter_profile as baseline
from run_phase297_replay import check

subgroup = baseline.subgroup
profile = subgroup.profile
PINS = {
    profile: "a2bd6691814904da1953f4468738caaf8c6599987fdc526e20d022d72743429f",
    subgroup: "da419924dd906c48728666b540f60dfd75c373c1c6999aab959b2eb0ec7dcbdf",
    baseline: "02eece59dedddfc05ea5d6324c382392c95c5b8e8fbe57d4a649d1cf6506780a",
}


def derive(module, start, end, replacements):
    """Retain the control's globals so that nested memory and host guards still see each other."""
    from hashlib import sha256

    data = Path(module.__file__).read_bytes()
    check(sha256(data).hexdigest() == PINS[module], "Unexpected observer source")
    source = data.decode()
    source = source[source.index(start):]
    if end:
        source = source[:source.index(end)]
    for old, new in replacements:
        check(source.count(old) == 1, "Ambiguous observer change")
        source = source.replace(old, new)
    local = {}
    exec(compile(source, f"<phase495-{module.__name__}>", "exec"), vars(module), local)
    function, = local.values()
    return function


POSITIONS = {"A": (0,14,28,42,54,56,69,70,84,96,98,111),
             "B": (0,14,28,40,54,56,69,70,82,96,98,111)}


def prepare(arm):
    checks = POSITIONS[arm]
    warm = 16
    check(type(warm) is int and warm in (2, 16) and
          (profile.WARM, profile.FULL_SAMPLES, profile.DIAGNOSTIC_SAMPLES) == (2, 12, 5),
          "Unexpected warmup arm or control schedule")
    extra = warm - 2
    count = 42 + extra
    # Preserve every instruction between the allocator reads, including the synchronized clock.
    loop = derive(profile, "def execute(mx, job, directory):", None, [
        ("for sample in range(-WARM, count):",
         f"warmups = {warm} if index == 0 and not diagnostic else WARM\n"
         "            for sample in range(-warmups, count):"),
        ("sample + WARM + 1", "sample + warmups + 1"),
    ])
    guarded = derive(subgroup, "def execute(mx, job, directory):", "def worker(args):", [
        ("reads % 14 == 0 or reads in (41, 83)", f"reads in {checks!r}"),
        ("reads == 84 and calls == 42", f"reads == {2 * count} and calls == {count}"),
    ])
    # Each diagnostic issues one additional detached forward. Count those completed
    # after the active full group and the ordinary full group independently.
    observed = derive(baseline, "@contextmanager\ndef observed(scene):", "def execute(mx, job, directory):", [
        ("groups, offset = divmod(updates, 21)", f"active = min(7, max(0, updates - {14 + extra}))"),
        ("updates + groups * 7 + max(0, offset - 14)", f"updates + active + max(0, updates - {35 + extra})"),
        ('proof["allocator_reads"] == 84', f'proof["allocator_reads"] == {2 * count}'),
        ('proof["tile_calls"] == 42', f'proof["tile_calls"] == {count}'),
        ("list(fixed.AXES) * 56", f"list(fixed.AXES) * {count + 14}"),
    ])
    return loop, guarded, observed


def execute(mx, original, directory, arm):
    check(original["scene"] == "room", "Room only")
    loop, guarded, observed = prepare(arm)
    with (patch.object(profile, "execute", loop), patch.object(subgroup, "execute", guarded),
          patch.object(baseline, "observed", observed)):
        result = baseline.execute(mx, original, directory)
    return dict(result, warmups=16)
