"""Observe a rendering-only row-copy stress test without changing the corrected planner."""

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __package__:
    from .phase385_installed_room_child import allocator, require, require_lease
    from .phase415_installed_filter_probe import host_guard
else:
    from phase385_installed_room_child import allocator, require, require_lease
    from phase415_installed_filter_probe import host_guard

BASE = 4096
CAP = 6 * 2**30
LIMIT = 2_000_000
TOL = 5e-6
STAGES = {"442": (1, ()), "443": (4, (0, 1, 2, 3)), "444": (12, (0, 2)), "445": (14, (2,))}
REPEATS = 3


def sha(array):
    return sha256(array.tobytes()).hexdigest()


def copies(params, count):
    require(count in (1, 4, 12, 14) and BASE*count <= 100000, "Unexpected multiplicity")
    result = {}
    for key, array in params.items():
        require(array.shape[0] == BASE and array.dtype == np.float32 and np.isfinite(array).all(),
                "Unexpected parameter field")
        result[key] = np.concatenate([array]*count, axis=0)
    return result


def witness():
    count = 19
    means = np.full((count, 2), 8, dtype=np.float32)
    conics = np.tile(np.eye(2, dtype=np.float32)*np.float32(.001), (count, 1, 1))
    opacity = np.full((count, 1), .75, dtype=np.float32)
    opacity[0] = .001
    colors = np.eye(3, dtype=np.float32)[np.arange(count) % 3]
    return means, conics, opacity, colors


def reference(order):
    # A direct double-precision pixel loop with a prescribed list, no tile planner.
    means, _, opacity, colors = [array.astype(np.float64) for array in witness()]
    frame = np.zeros((17, 17, 3), dtype=np.float64)
    cut = stopped = 0
    for y in range(17):
        for x in range(17):
            remain = 1.
            for i in order:
                u, v = means[i]
                power = -.0005*((x-u)**2+(y-v)**2)
                alpha = -math.expm1(-math.exp(power)*opacity[i, 0])
                if alpha < 1/255:
                    cut += 1
                    continue
                next_t = remain*(1-alpha)
                if next_t < .0001:
                    stopped += 1
                    break
                frame[y, x] += remain*alpha*colors[i]
                remain = next_t
    return frame, cut, stopped


def signature(frame):
    return dict(frame_sha256=sha(frame), decoded_sha256=sha((np.clip(frame, 0, 1)*255).astype(np.uint8)))


def tiny(mx):
    from mlx_gs.training.bounded_tiles_keyfix import tile_plan
    from mlx_gs.renderer.projected_metal import composite

    means, q, opacity, colors = map(mx.array, witness())
    ids, offsets = tile_plan(means, mx.full((19,), 32., dtype=mx.float32), mx.array([True]*19),
                             mx.ones((19,), dtype=mx.float32), 17, 17)
    require(np.array_equal(np.asarray(ids), np.tile(np.arange(19), 4)) and
            np.array_equal(np.asarray(offsets), np.arange(5)*19), "Equal-depth native order changed")
    frame = np.asarray(composite(means, q, opacity, colors, ids, offsets, mx.zeros((3,), dtype=mx.float32), 17, 17, 16))
    expected, cut, stopped = reference(range(19))
    maximum = float(np.max(np.abs(frame-expected)))
    require(frame.dtype == np.float32 and frame.shape == expected.shape and maximum <= TOL and cut == stopped == 289,
            "Cutoff, cancellation or analytical reference differs")
    return dict(**signature(frame), max_abs=maximum, ids_sha256=sha(np.asarray(ids)), interactions=ids.size,
                cut=cut, stopped=stopped, tolerance=TOL)


def inspect_plan(mx, keyfix, record, count, expected):
    means, radii, visible, depths, height, width, ids_dev, offsets_dev = record
    ids, offsets = map(np.asarray, (ids_dev, offsets_dev))
    w = (width+15)//16
    h = (height+15)//16
    n = BASE*count
    require(means.shape == (n, 2) and ids.dtype == offsets.dtype == np.int32 and
            offsets.shape == (w*h+1,) and ids.shape == (expected,) and 0 < expected <= LIMIT and
            offsets[0] == 0 and offsets[-1] == expected and np.all(np.diff(offsets) >= 0) and
            ids.min() >= 0 and ids.max() < n, "Invalid tile list bounds")
    xy = np.asarray(means)
    r = np.asarray(radii)[:, None]
    lo = np.clip(np.floor((xy-r)/16).astype(np.int32), 0, [w-1, h-1])
    hi = np.clip(np.floor((xy+r)/16).astype(np.int32), 0, [w-1, h-1])
    counts = np.prod(hi-lo+1, axis=1)*np.asarray(visible)
    require(np.array_equal(np.bincount(ids, minlength=n), counts) and
            np.all(counts.reshape(count, BASE) == counts[:BASE]), "Expanded row footprints differ")
    bins = np.asarray(keyfix.tile_depth_keys(mx.zeros((n,), dtype=mx.int32), mx.arange(n, dtype=mx.int32),
                                            depths, xp=mx))
    require(np.all(bins.reshape(count, BASE) == bins[:BASE]), "Copy depth keys differ")
    # Membership plus strict within-tile order excludes duplicate rows. Equality
    # of each total to its rectangle area then proves completeness.
    ties = 0
    for tile, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        current = ids[start:end]
        if not len(current):
            continue
        position = (tile % w, tile // w)
        keys = bins[current]
        tied = keys[1:] == keys[:-1]
        ties += int(tied.sum())
        require(np.all(lo[current] <= position) and np.all(hi[current] >= position) and
                np.all(keys[1:] >= keys[:-1]) and np.all(np.diff(current)[tied] > 0),
                "Tile membership or stable tied-key order differs")
    require(ties >= expected-expected//count, "Insufficient actual repeated keys")
    return dict(ids_sha256=sha(ids), offsets_sha256=sha(offsets), ties=ties, key_sha256=sha(bins))


def run_case(mx, preview, keyfix, item, folder, checkpoint, out, copies_count, hosts):
    index = item["case"]
    descriptor, header, original = preview.load_preview(folder / f"case-{index}.json", item["descriptor_sha256"], checkpoint)
    require(descriptor["renderer"] == preview.KEYFIX_RENDERER and descriptor["camera"]["role"] == "train" and
            header["steps"] == 241 and header["population"] == BASE, "Unexpected Room training fixture")
    rows = []
    for count in (1, copies_count):
        hosts.append(host_guard())
        params = copies(original, count)
        require({name: sha(v) for name, v in params.items()} == item["fields"][str(count)],
                "Copy ordering or row values differ")
        expected = item["signature"]["interactions"]*count
        require(0 < expected <= item["padded"]*count < 1_800_000 and BASE*count <= 100_000,
                "Conservative fixture admission failed")
        captured = []
        plan = keyfix.tile_plan

        def observe(*args):
            ids, offsets = plan(*args)
            require(ids.size == expected and args[0].shape[0] == BASE*count, "Actual workload differs")
            captured.append((*args, ids, offsets))
            return ids, offsets

        first = None
        for trial in range(1 if count == 1 else REPEATS):
            with patch.object(keyfix, "tile_plan", observe):
                frame, render = preview.render_frame(descriptor, params)
            record, = captured
            proof = inspect_plan(mx, keyfix, record, count, expected)
            captured.clear()
            del record
            sig = dict(**signature(frame), interactions=render["interactions"])
            require(render["device"] == "Apple M4" and sig["interactions"] == expected and
                    math.isfinite(render["seconds"]) and render["seconds"] > 0 and render["memory"]["cache_bytes"] <= CAP,
                    "Unexpected render or allocator result")
            if trial == 0:
                receipt = dict(case=index, copies=count, **sig)
                preview.publish(out / f"case-{index}-x{count}", frame, receipt)
                first = sig, proof
                png = receipt["png_sha256"]
            require(first == (sig, proof) and (count > 1 or dict(**sig, png_sha256=png) == item["signature"]),
                    "Repeated output or historical anchor differs")
            memory = allocator(mx)
            require(memory["cache"] <= CAP, "Cache exceeded cap")
            rows.append(dict(case=index, copies=count, trial=trial, population=count*BASE, render=render,
                             signature=sig, png_sha256=png, plan=proof, allocator=memory))
    return rows


def main():
    fd = require_lease()
    import mlx.core as mx
    from mlx_gs import preview_checkpoint as preview
    from mlx_gs.training import bounded_tiles_keyfix as keyfix, bounded_tiles

    _, mode, stage, path, expected, checkpoint, output = sys.argv
    count, indices = STAGES[stage]
    require(mode in ("source", "installed") and bounded_tiles.MAX_POINTS == preview.codec.MAX_ROWS == 100000 and
            bounded_tiles.MAX_INTERACTIONS == LIMIT and bounded_tiles.TILE_SIZE == 16, "Changed renderer limits")
    manifest = json.loads(preview.read_verified(path, expected, 16384), object_pairs_hook=preview.unique_object)
    require(manifest["stage"] == stage and [row["case"] for row in manifest["cases"]] == list(indices),
            "Unexpected case sequence")
    out = Path(output)
    out.mkdir(mode=0o700)
    mx.set_cache_limit(CAP)
    hosts = [host_guard()]
    before = allocator(mx)
    with mx.stream(mx.gpu):
        oracle = tiny(mx)
        rows = []
        for item in manifest["cases"]:
            rows.extend(run_case(mx, preview, keyfix, item, Path(path).parent, checkpoint, out, count, hosts))
    after = allocator(mx)
    hosts.append(host_guard())
    require(mx.set_cache_limit(CAP) == CAP and require_lease() == fd, "Changed lease or cache")
    print(json.dumps(dict(status="PASS", pid=os.getpid(), stage=stage, mode=mode, oracle=oracle, rows=rows, hosts=hosts,
                          before=before, after=after), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
