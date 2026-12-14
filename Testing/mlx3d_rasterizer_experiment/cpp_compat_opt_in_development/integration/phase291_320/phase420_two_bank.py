"""Alternate two threadgroup banks under the Phase 401 uniform reverse traversal."""

from functools import lru_cache

import numpy as np

from phase291_320 import phase401_raster_subgroup_liveness as original

check = original.require
sha = original.source_hash
BARRIER = '        threadgroup_barrier(mem_flags::mem_threadgroup);\n'
CONTROL = 'fa1b608ae8f8564058569035fc9491190f05e0f970165f0f4ffa7eace20991ca'
HEADER = '275a0d6905a5f0d71c6983b8ea8c1acb3881d805d6975f2112547a78f8a34375'
LENGTHS = (0, 1, 2, 3, 4, 257, 256, 513, 512)
EDITS = (
    ('float subtotals[8][17];', 'float subtotals[2][8][17];'),
    ('subtotals[simd_id][k]=sum;', 'subtotals[j&1][simd_id][k]=sum;'),
    ('subtotals[simd_id][k]=0.0f;', 'subtotals[j&1][simd_id][k]=0.0f;'),
    ('sum+=subtotals[g][lane];', 'sum+=subtotals[j&1][g][lane];'),
    ('partials[17*j+lane]=sum;\n        }\n' + BARRIER, 'partials[17*j+lane]=sum;\n        }\n'),
)


def shader():
    _, source, _, alpha, factors = original.shader_sources()
    check(sha(source.encode()) == CONTROL and sha((alpha+factors).encode()) == HEADER,
          "Unrecognized subgroup control")
    new = source
    for old, changed in EDITS:
        new = original.replace_once(new, old, changed)
    reverse = new
    for old, changed in reversed(EDITS):
        reverse = original.replace_once(reverse, changed, old)
    traversal = new.split("for (int j=stop-1;j>=start;--j) {")[1]
    writers, readers = traversal.split(BARRIER)
    check(source == reverse and source.count(BARRIER) == 2 and new.count(BARRIER) == 1 and
          all(word not in traversal for word in ("break", "continue", "return")) and
          writers.count("subtotals[j&1]") == 2 and readers.count("subtotals[j&1]") == 1 and
          "for (uint g=0;g<8;++g) sum+=" in readers and "partials[17*j+lane]=sum;" in readers,
          "Uniform replay, liveness writes, or ordered combine differ")
    return new, alpha+factors


def dependencies(banks):
    # Epoch k begins after k barriers. W(k) is in epoch k and R(k) in
    # epoch k+1. All readers must finish before a new writer aliases W(k).
    visits = 0
    for start in range(2):
        for count in LENGTHS:
            last_reads = {}
            for epoch, j in enumerate(range(start+count-1, start-1, -1)):
                bank = j % banks
                if bank in last_reads and last_reads[bank] >= epoch:
                    raise ValueError("Same-epoch overwrite")
                last_reads[bank] = epoch+1
                visits += 1
    return visits


def cpu_preflight():
    new, header = shader()
    try:
        dependencies(1)
    except ValueError as error:
        check(str(error) == "Same-epoch overwrite", "Unexpected negative control")
    else:
        raise ValueError("Unsafe one-bank design accepted")
    return dict(control_tile_sha256=CONTROL, candidate_tile_sha256=sha(new.encode()),
                header_sha256=sha(header.encode()), lengths=list(LENGTHS),
                one_bank_rejected=True, epoch_checks=dependencies(2), scratch_bytes=2*8*17*4,
                barriers_per_slot=1, native_execution=False)


@lru_cache(maxsize=1)
def _kernel():
    from phase140_gpu_lease import require_inherited_lease
    require_inherited_lease()
    import mlx.core as mx

    source, header = shader()
    return mx.fast.metal_kernel("splat_phase420_two_bank_tiles", list(original.TILE_INPUTS),
                                ["partials"], source, header=header)


def candidate_kernels(control):
    from phase140_gpu_lease import require_inherited_lease
    require_inherited_lease()
    return control[0], _kernel(), control[2]


def stress(mx, engine, control, candidate, directory, guard):
    from phase140_gpu_lease import require_inherited_lease
    require_inherited_lease()
    # Ragged right and bottom edges, including a one-pixel corner. All
    # lists stay below early termination to keep stressing late live slots.
    size = 33
    offsets = np.cumsum((0, *LENGTHS), dtype=np.int32)
    means = np.array([[0, 0], [8, 8], [3, 9], [32, 32]], dtype=np.float32)
    conics = np.tile(np.eye(2, dtype=np.float32), (4, 1, 1))
    conics[:3] *= np.float32(1e-6)
    opacity = np.array([[.002], [.010], [.005], [.010]], dtype=np.float32)
    colors = np.array([[.1, .2, .3], [.4, .5, .6], [.7, .8, .9], [.2, .8, .4]], dtype=np.float32)
    cotangent = np.linspace(-.17, .13, size*size*3, dtype=np.float32).reshape(size, size, 3)
    factors = np.full((4, 36), .25, dtype=np.float32)
    factors[:, :5] = (1, 0, 1, 0, 1)
    clamped = np.array([True, False, True, False])
    spec = np.array([size, size, 16], dtype=np.uint32)
    rows = []
    for shift in range(4):
        host = guard.host_guard()
        ids = (np.arange(offsets[-1], dtype=np.int32)+shift) % 4
        args = [mx.array(a) for a in (means, conics, opacity, colors, ids, offsets, cotangent,
                                      factors, clamped, spec)]
        left, right = engine.raw_candidates(mx, control[1], candidate[1], args)
        files = {}
        for label, values in (("control", left), ("candidate", right)):
            path = directory / f"stress-{shift}-{label}.npy"
            with path.open("xb") as stream:
                np.save(stream, values, allow_pickle=False)
            files[label] = engine.digest(path)
        check(left.shape == (int(offsets[-1]), 17) and np.min(left) < 0 < np.max(left)
              and not np.any(left[ids == 0]) and not np.any(left[ids == 2, 10:])
              and np.any(left[ids == 2, :10]) and np.any(left[ids == 1, 10:]),
              "Missing signed, dead, clamped or live stress coverage")
        rows.append(dict(shift=shift, slots=len(ids), partials_sha256=files,
                         exact=engine.exact_raw(left, right), host=host, memory=engine.memory(mx)))
    return rows
