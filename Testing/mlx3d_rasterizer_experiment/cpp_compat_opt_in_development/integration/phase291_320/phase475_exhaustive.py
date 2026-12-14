"""Complete the authenticated Room training-only pair graph with CPU SIFT."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

import phase475_pairs as bounded

base, probe = bounded.base, bounded.probe
require, digest = base.require, base.digest
RUN = "phase475d-pairs-20261214-181912"
RUNNER = "fb4dfdb44baee17ec51da8b1c2ca60523f4972d715d365f0339799b5d4a2d291"
RECEIPT = "dd82abbedb7a89986b24783aef03dc684e6760e8d2fe5ccddb414f8de7b4be7a"
INPUT = "561c3f8f80d6915a15b4246432e19bd0bbfb49eb63a6ca9f157458e1a4ca945e"


def validate(np, path, images, expected, planned):
    result = {}
    with probe.readonly(path) as db:
        sizes = dict(db.execute("SELECT image_id,rows FROM keypoints"))
        require(set(sizes) == set(images), "Forbidden image")
        raw = {}
        for table in bounded.TABLES:
            require(bounded.keys(db, table) == expected, "Incomplete pair table")
            counts = Counter()
            linked = {name: [] for name in probe.MISSING}
            for pid, n, cols, blob in db.execute(f"SELECT pair_id, rows, cols, data FROM {table} ORDER BY pair_id"):
                a, b = divmod(pid, base.PAIR_FACTOR)
                require(a < b and cols == 2 and n >= 0 and len(blob or b"") == n * 8, "Invalid match dimensions")
                if table == "matches":
                    raw[pid] = n
                else:
                    require(n <= raw[pid], "Invalid inlier count")
                if not n:
                    continue
                indices = np.frombuffer(blob, dtype="<u4").reshape(n, 2)
                require(indices[:, 0].max() < sizes[a] and indices[:, 1].max() < sizes[b], "Invalid keypoint index")
                counts["nonempty"] += 1
                counts["correspondences"] += n
                if pid in planned:
                    counts["new_nonempty"] += 1
                    counts["new_correspondences"] += n
                for x, y in ((a, b), (b, a)):
                    if images[x] in linked:
                        linked[images[x]].append([images[y], n])
            result[table] = dict(rows=len(expected), counts=dict(counts), missing=linked)
    return result


def run(root, wheel, out):
    require(digest(Path(bounded.__file__)) == RUNNER and
            all(digest(bounded.HERE / key) == pin for key, pin in bounded.PINS.items()), "Frozen source changed")
    base.authenticate_pycolmap(wheel)
    import numpy as np
    import pycolmap as pc
    require(sys.version_info[:3] == (3, 11, 16) and np.__version__ == "2.4.6" and
            pc.__version__ == "3.13.0" and not pc.has_cuda, "Incorrect CPU runtime")
    source = root / "phase326-room-20261209-203629"
    original = source / "training.db"
    proof = probe.authenticate_source(source)
    receipt = root / RUN / "receipt.json"
    require(digest(receipt) == RECEIPT, "Phase 475D receipt changed")
    report = json.loads(receipt.read_text())
    candidate = receipt.parent / "candidate-training.db"
    require(report["status"] == "PASS" and report["candidate_sha256"] == digest(candidate) == INPUT and
            digest(receipt.parent / "protocol.json") == report["protocol_sha256"], "Candidate identity differs")
    names = base.split(bounded.HERE / "phase325_room_metadata_split.json")
    images, old, extra, remaining, groups = bounded.plan(original, names)
    features = probe.feature_digest(original)
    bounded.verify(original, candidate, features, old, extra, [])
    retained = old | set(extra)
    planned = set(remaining)
    expected = retained | planned
    require(len(expected) == 32385 and len(retained) == 4364 and len(planned) == 28021 and
            out.parent.resolve(strict=True) == root, "Unexpected count or destination")
    out.mkdir(mode=0o700)
    base.write_stage(out / "protocol.json", phase="475D2", runner_sha256=digest(Path(__file__)),
                     source_sha256=RUNNER, parent_receipt_sha256=RECEIPT, input_sha256=INPUT,
                     original=proof, wheel_sha256=base.WHEEL_SHA256, split_sha256=base.MANIFEST_SHA256,
                     cpu_threads=3, seed=17, device="cpu", block_size=32, feature_hashes=features,
                     old_rows=len(retained), missing_pairs=remaining, original_groups=groups,
                     input_pixel_reads=0, heldout_reads=0)
    target = out / "candidate-training.db"
    shutil.copyfile(candidate, target)
    require(digest(target) == INPUT, "Copy differs")
    pc.set_random_seed(17)
    start = perf_counter()
    pc.match_exhaustive(str(target), matching_options=pc.FeatureMatchingOptions(num_threads=3, use_gpu=False),
                        pairing_options=pc.ExhaustivePairingOptions(block_size=32), device=pc.Device.cpu)
    elapsed = perf_counter() - start
    bounded.verify(original, target, features, old, [*extra, *remaining], [])
    require(probe.retained_pairs(candidate, target) == dict.fromkeys(bounded.TABLES, 4364),
            "Existing matches or geometries changed")
    support = validate(np, target, images, expected, planned)
    require(digest(candidate) == INPUT and probe.authenticate_source(source) == proof and
            "mlx.core" not in sys.modules, "Parent or CPU environment changed")
    base.write_stage(out / "receipt.json", phase="475D2", status="PASS", protocol_sha256=digest(out / "protocol.json"),
                     input_sha256=INPUT, candidate=target.name, candidate_sha256=digest(target),
                     old_rows_preserved=len(retained), new_rows=len(planned), total_rows=len(expected),
                     images=len(images), matching_seconds=elapsed, support=support, skip_markers=0,
                     pixel_reads=0, heldout_reads=0, mapper_launched=False)


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.update(OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "wheel", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(strict=True), args.wheel, args.out)

