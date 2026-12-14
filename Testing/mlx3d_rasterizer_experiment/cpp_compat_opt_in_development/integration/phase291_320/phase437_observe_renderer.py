"""Soak authenticated installed corrected previews in a single Metal process."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

from phase385_installed_room_child import allocator, require, require_lease

from phase415_installed_filter_probe import host_guard

FRAMES = 4096


def inputs(path, expected, stage):
    from mlx_gs import preview_checkpoint as preview

    schedule = json.loads(preview.read_verified(path, expected, 16_384), object_pairs_hook=preview.unique_object)
    scenes = ("kitchen", "room") * (2 if stage == "437" else 4)
    require(tuple(row["scene"] for row in schedule) == scenes, "Unexpected mixed-scene renderer order")
    cache, cases = {}, []
    for index, row in enumerate(schedule):
        scene = row["scene"]
        descriptor_path = path.parent / f"case-{index}.json"
        if scene not in cache:
            descriptor, header, fields = preview.load_preview(
                descriptor_path, row["descriptor_sha256"], row["checkpoint"])
            require(header["steps"] == (600 if scene == "kitchen" else 241) and header["population"] == 4096,
                    "Unexpected mixed-scene renderer endpoint")
            cache[scene] = descriptor, fields
        else:
            original, fields = cache[scene]
            descriptor = json.loads(preview.read_verified(descriptor_path, row["descriptor_sha256"],
                                    preview.DESCRIPTOR_LIMIT), object_pairs_hook=preview.unique_object)
            preview.validate_descriptor(descriptor)
            require(all(descriptor[key] == original[key] for key in original if key != "camera"),
                    "Camera switch changed checkpoint, renderer or scene provenance")
        require(descriptor["camera"]["role"] == "train" and descriptor["renderer"] == preview.KEYFIX_RENDERER
                and descriptor["checkpoint_sha256"] == row["checkpoint_sha256"],
                "Renderer selected an unexpected fixture")
        cases.append((row, descriptor, fields))
    require(len(cache) == 2, "Expected two authenticated scene parameter sets")
    return cases


def main():
    fd = require_lease()
    import mlx.core as mx
    import numpy as np
    from mlx_gs import preview_checkpoint as preview

    _, schedule, expected_sha, output_path, stage = sys.argv
    require(stage in ("437", "438", "439"), "Unexpected renderer stage")
    cases = inputs(Path(schedule), expected_sha, stage)
    out = Path(output_path)
    out.mkdir(mode=0o700)
    cap = 6 * 2**30
    mx.set_cache_limit(cap)
    before = allocator(mx)
    readings = []
    hosts = []
    repeats = FRAMES // len(cases)
    if stage == "439":
        order = ((cycle, index) for parity in (0, 1) for cycle in range(repeats)
                 for index in range(parity, len(cases), 2))
    else:
        order = ((cycle, index) for cycle in range(repeats) for index in range(len(cases)))
    for ordinal, (cycle, index) in enumerate(order):
        if ordinal % 128 == 0:
            hosts.append(dict(completed=ordinal, **host_guard()))
            require(require_lease() == fd, "Soak lease changed")
        row, descriptor, fields = cases[index]
        frame, render = preview.render_frame(descriptor, fields)
        pixels = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
        signature = dict(frame_sha256=sha256(frame.tobytes()).hexdigest(),
                         decoded_sha256=sha256(pixels.tobytes()).hexdigest(),
                         interactions=render["interactions"])
        expected = row["signature"]
        require(all(expected[k] == value for k, value in signature.items())
                and render["device"] == "Apple M4" and 0 < render["interactions"] <= 2_000_000
                and math.isfinite(render["seconds"]) and render["seconds"] > 0
                and render["memory"]["cache_bytes"] <= cap
                and render["memory"]["active_bytes"] + render["memory"]["cache_bytes"] <= 13 * 2**30, "Soak frame diverged or exceeded resource bounds")
        if cycle == 0:
            receipt = dict(case=index, descriptor_sha256=row["descriptor_sha256"], **signature)
            preview.publish(out / f"case-{index}", frame, receipt)
            require(receipt["png_sha256"] == expected["png_sha256"], "Soak first PNG differs from Phase 394")
        readings.append(dict(cycle=cycle, case=index, frame_sha256=signature["frame_sha256"],
                             decoded_sha256=signature["decoded_sha256"], **render))
    hosts.append(dict(completed=FRAMES, **host_guard()))
    after = allocator(mx)
    require(mx.set_cache_limit(cap) == cap and require_lease() == fd, "Soak cache or lease changed")
    print(json.dumps(dict(status="PASS", pid=os.getpid(), stage=stage, hosts=hosts, cycles=repeats, cache_limit_bytes=cap,
                          before=before, after=after, readings=readings), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
