"""Run a bounded renderer schedule in the source or isolated installed interpreter."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

if __package__:
    from .phase385_installed_room_child import allocator, require, require_lease
else:
    from phase385_installed_room_child import allocator, require, require_lease


def main():
    fd = require_lease()
    import mlx.core as mx
    import numpy as np
    from mlx_gs import preview_checkpoint as preview

    _, mode, manifest_path, expected_sha, checkpoint_path, output_path = sys.argv
    manifest = json.loads(preview.read_verified(manifest_path, expected_sha, 16_384),
                          object_pairs_hook=preview.unique_object)
    preview.require_fields(manifest, ("scene", "cases"), "renderer schedule")
    require(mode in ("source", "installed") and manifest["scene"] in ("kitchen", "room")
            and len(manifest["cases"]) == 4, "Invalid renderer schedule")
    out = Path(output_path)
    out.mkdir(mode=0o700)
    cap = 6 * 2**30
    mx.set_cache_limit(cap)
    before = allocator(mx)
    cases = []
    for index, item in enumerate(manifest["cases"]):
        require(item["name"] == f"case-{index}", "Unexpected camera order")
        path = Path(manifest_path).parent / (item["name"] + ".json")
        descriptor, header, params = preview.load_preview(path, item["descriptor_sha256"], checkpoint_path)
        require(descriptor["camera"]["role"] == "train" and descriptor["renderer"] == preview.KEYFIX_RENDERER
                and header["population"] == 4096 and header["steps"] == (600 if manifest["scene"] == "kitchen" else 241),
                "Unexpected renderer endpoint or camera role")
        cases.append((item, descriptor, params))

    cycles = 33 if mode == "installed" else 1
    rows = []
    for cycle in range(cycles):
        for item, descriptor, params in cases:
            frame, render = preview.render_frame(descriptor, params)
            require(render["device"] == "Apple M4" and 0 < render["interactions"] <= 2_000_000
                    and math.isfinite(render["seconds"]) and render["seconds"] > 0
                    and render["memory"]["cache_bytes"] <= cap, "Renderer exceeded a device or resource guard")
            pixels = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
            reading = dict(cycle=cycle, case=item["name"], frame_sha256=sha256(frame.tobytes()).hexdigest(),
                           decoded_sha256=sha256(pixels.tobytes()).hexdigest(), **render)
            if cycle == 0:
                receipt = {"case": item["name"], "descriptor_sha256": item["descriptor_sha256"],
                           "frame_sha256": reading["frame_sha256"]}
                preview.publish(out / item["name"], frame, receipt)
                reading["png_sha256"] = receipt["png_sha256"]
            rows.append(reading)
    after = allocator(mx)
    require(mx.set_cache_limit(cap) == cap and require_lease() == fd, "Renderer cache or lease changed")
    print(json.dumps(dict(status="PASS", mode=mode, scene=manifest["scene"], pid=os.getpid(), cycles=cycles,
                          cache_limit_bytes=cap, before=before, after=after, readings=rows),
                     sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
