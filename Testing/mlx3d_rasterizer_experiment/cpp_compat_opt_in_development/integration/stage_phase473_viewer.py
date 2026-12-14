"""Authenticate recovered Room bytes and stage a fresh viewer library on CPU."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys

from PIL import Image

import phase436_renderer_controls as control
import run_phase468_room_reconstruction as training
from qualification_common import ROOT, digest
from run_phase297_replay import check

sys.path.insert(0, str(ROOT / "Native/SplatApple"))
import library as archive

REPORT = "c0223433fcac0d49ddd599afd4574bcaa46b207362640d6b6348a286927ee505"
RENDER = "ef57c096701cd09cc5b2ca12a5e2cddedac2af8742e68a06645c8aeb593c487f"
CATALOG = "d970e9b6901f52b304ff9111da4bfe08513f22f702fb80d278a57631d1d30c10"
DESCRIPTOR = "704c738cf5b2007d1136ff482ecfff77775a92323caf9531b1ba4e470ab45ea6"
coverage = control.coverage
verified = coverage.preview.read_verified


def stage(report, render, library, out):
    check(not os.path.lexists(out), "Require fresh viewer folder")
    run, folder, workers = control.archived(report, REPORT, "468", training.jobs("468"))
    matrix = run["matrix"]
    check(matrix["exact_recovery"] and matrix["exact_phase380"] and matrix["tensor_count"] == 19,
          "Incomplete Room recovery")
    recovered, preview = [folder / (row["name"] + ".private") for row in workers[2:]]
    endpoint, frame = matrix["literal"][1:]
    train = coverage.read_verified(recovered / "receipt.json", endpoint["receipt_sha256"])
    receipt = coverage.read_verified(preview / "receipt.json", frame["receipt_sha256"])
    descriptor = coverage.read_verified(recovered / "preview.json", DESCRIPTOR)
    live = coverage.read_verified(render, RENDER)
    supervisor = coverage.read_verified(render.parent / "supervisor.json", live["supervisor_sha256"], 8 * 2**20)
    view = live["matrix"]
    check(live["status"] == supervisor["status"] == "PASS" and live["owner_closed"] and
          supervisor["matrix"] == view and view["scene"] == "room" and view["case"] == 0 and
          view["step"] == 241 and view["camera"] == "train-0138" and view["size"] == [384, 256],
          "Live Room control differs")
    with control.environment() as root:
        _, historical, saved, _, signature = coverage.inputs("room", root)
    camera = render.parent / "supervisor_artifacts/camera.json"
    check(train["preview_descriptor_sha256"] == receipt["descriptor_sha256"] == DESCRIPTOR and
          descriptor == saved and coverage.canonical(descriptor) == verified(camera, view["descriptor_sha256"], 2**20),
          "Recovered and installed camera descriptors differ")
    model = verified(recovered / "model.splat", view["checkpoint_sha256"], 32 * 2**20)
    png = verified(preview / "preview.png", view["png_sha256"], 8 * 2**20)
    with Image.open(BytesIO(png), formats=("PNG",)) as image:
        check(image.mode == "RGB" and list(image.size) == view["size"], "Unexpected preview raster")
        rgb = sha256(image.tobytes()).hexdigest()
    check(view["checkpoint_sha256"] == train["checkpoint_sha256"] == receipt["checkpoint_sha256"] ==
          descriptor["checkpoint_sha256"] == digest(historical) and
          all(view[key] == value for key, value in signature.items()) and
          view["frame_sha256"] == train["preview_frame_sha256"] == receipt["frame_sha256"] and
          view["interactions"] == train["preview_interactions"] == receipt["render"]["interactions"] and
          view["decoded_sha256"] == rgb == frame["decoded_rgb_sha256"] and
          png == verified(render.parent / "preview.png", receipt["png_sha256"], 8 * 2**20),
          "Checkpoint, float frame, interaction count, PNG or RGB differs")

    originals = archive.library()
    check({entry.name for entry in library.iterdir()} == set(originals) and
          digest(library / "catalog.json") == CATALOG and "mlx.core" not in sys.modules,
          "Viewer inventory differs")
    staged = {}
    for name, expected in originals.items():
        data = verified(library / name, sha256(expected).hexdigest(), len(expected))
        if name == "room.splat":
            check(data == model, "Archived model differs")
            data = model
        elif name == "room-0.png":
            check(data == png, "Archived preview differs")
            data = png
        staged[name] = data

    out.mkdir(mode=0o700)
    for name, data in staged.items():  # Catalog last, after fresh and retained assets.
        with (out / name).open("xb") as stream:
            stream.write(data)
        verified(out / name, sha256(originals[name]).hexdigest(), len(data))
    return dict(phase=473, status="PASS", report_sha256=REPORT, render_sha256=RENDER,
                recovered_model=workers[2]["name"], fresh_preview=workers[3]["name"],
                descriptor_sha256=DESCRIPTOR, canonical_sha256=view["descriptor_sha256"],
                semantic_identity=True, checkpoint_sha256=view["checkpoint_sha256"], **signature,
                library_files=len(staged), catalog_sha256=CATALOG, source_sha256=digest(Path(__file__)))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("report", "render", "library", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    print(json.dumps(stage(**vars(parser.parse_args())), sort_keys=True, allow_nan=False))

