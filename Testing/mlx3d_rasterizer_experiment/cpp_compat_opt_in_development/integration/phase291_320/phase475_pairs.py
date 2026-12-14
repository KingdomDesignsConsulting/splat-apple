"""Extend only the authenticated Room training feature graph on CPU. No image reads."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from itertools import combinations, product
import os
from pathlib import Path
import shutil
import sqlite3
import sys
from time import perf_counter

import probe_phase326_room_targeted_pairs as probe
import run_phase326_room_train_map as base

require = base.require
digest = base.digest
HERE = Path(__file__).resolve().parent
TABLES = ("matches", "two_view_geometries")
PINS = {
    "run_phase326_room_train_map.py": "c7c0c65a487db4ee629c3b55ba15b05ad0c4c2e65187dd10b6ffeab559c81338",
    "probe_phase326_room_targeted_pairs.py": "8e69ce6de665d798e3a628a03eb694c05c9b0b17e12ee9e1d2f286d9cd09ed76",
    "merge_phase326_room_submaps.py": "39ec2b292e06e2402574695eb1f9aef9c8fdf978bdd16731e604be274633c6c5",
    "recover_phase326_sqlite_header.py": "459e1a227c25fe12a73fb383cf7edf99465e00cca2357f5e44ed0d6cd7418330",
    "repair_phase326_room_overlap24.py": "ac5fe5054d040f402e268790afd8a8db1906a3f12ad90d0ebe21354f83be2802",
}


def pair(a, b):
    return min(a, b) * base.PAIR_FACTOR + max(a, b)


def keys(db, table):
    return {row[0] for row in db.execute(f"SELECT pair_id FROM {table}")}


def plan(database, names):
    with probe.readonly(database) as db:
        images = dict(db.execute("SELECT image_id, name FROM images ORDER BY name"))
        old = keys(db, TABLES[0])
        require(list(images.values()) == names and len(names) == 255 and len(old) == 1785 and
                old == keys(db, TABLES[1]), "Expected the exact training-only graph")
    ids = list(images)
    groups = {"dense": combinations(ids[-32:], 2), "cross": product(ids[-6:], ids[:-32])}
    for gap in (3, 5, 6, 7):
        groups[f"gap_{gap}"] = zip(ids, ids[gap:])
    planned, counts = set(), {}
    for group, edges in groups.items():
        fresh = {pair(i, j) for i, j in edges} - old - planned
        counts[group] = len(fresh)
        planned.update(fresh)
    all_pairs = {pair(i, j) for i, j in combinations(ids, 2)}
    skipped = all_pairs - old - planned
    require(old <= all_pairs and list(counts.values()) == [367, 1320, 223, 223, 223, 223] and
            len(planned) == 2579 and len(skipped) == 28021, "Unexpected pair coverage")
    return images, old, sorted(planned), sorted(skipped), counts


def mask(database, scratch, skipped):
    # No imported-pairs matcher in this wheel. Mark excluded pairs as already
    # processed in a disposable copy only. The candidate starts from the original.
    shutil.copyfile(database, scratch)
    require(digest(scratch) == probe.INITIAL_MUTATED_DB_SHA256, "Scratch copy changed")
    with closing(sqlite3.connect(scratch)) as db, db:
        db.executemany("INSERT INTO matches VALUES (?,0,2,NULL)", ((i,) for i in skipped))
        db.executemany("INSERT INTO two_view_geometries VALUES (?,0,2,NULL,0,NULL,NULL,NULL,NULL,NULL)",
                       ((i,) for i in skipped))
    probe.require_empty_wal(scratch)


def verify(database, current, features, old, planned, skipped):
    probe.require_empty_wal(current)
    require(probe.retained_pairs(database, current) == dict.fromkeys(TABLES, 1785) and
            probe.feature_digest(current) == features, "Historical matches or features changed")
    with probe.readonly(database) as source, probe.readonly(current) as db:
        require(db.execute("PRAGMA quick_check").fetchall() == [("ok",)] and
                not db.execute("PRAGMA foreign_key_check").fetchall(), "Invalid SQLite copy")
        tables = {name for name, in source.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        require(tables == {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")},
                "Unexpected database schema")
        for table in tables.difference(TABLES, {"keypoints", "descriptors"}):
            sql = f'SELECT * FROM "{table}" ORDER BY rowid'
            require(list(db.execute(sql)) == list(source.execute(sql)), "Changed camera, image or frame rows")
        expected = old | set(planned) | set(skipped)
        for table in TABLES:
            require(keys(db, table) == expected, "Missing or unplanned pair")
            empty = (0, 2, None) if table == "matches" else (0, 2, None, 0, None, None, None, None, None)
            for i in skipped:
                row = db.execute(f"SELECT * FROM {table} WHERE pair_id=?", (i,)).fetchone()
                require(row[1:] == empty, "Matcher altered an excluded pair")


def support(np, scratch, candidate, planned, images):
    result = {}
    with probe.readonly(scratch) as origin, probe.readonly(candidate) as db:
        sizes = dict(db.execute("SELECT image_id, rows FROM keypoints"))
        raw = {}
        for table in TABLES:
            counts = Counter()
            neighbors = defaultdict(list)
            sql = f"SELECT * FROM {table} WHERE pair_id=?"
            for i in planned:
                row = db.execute(sql, (i,)).fetchone()
                require(row == origin.execute(sql, (i,)).fetchone(), "Transferred row differs")
                _, n, cols, blob = row[:4]
                a, b = divmod(i, base.PAIR_FACTOR)
                require(cols == 2 and n >= 0 and len(blob or b"") == n * 8, "Unexpected correspondence shape")
                if table == "matches":
                    raw[i] = n
                else:
                    require(n <= raw[i], "More geometric inliers than raw matches")
                if n:
                    indices = np.frombuffer(blob, dtype="<u4").reshape(n, 2)
                    require(indices[:, 0].max() < sizes[a] and indices[:, 1].max() < sizes[b],
                            "Feature index outside database")
                    counts["nonempty"] += 1
                    counts["correspondences"] += n
                    for target, other in ((a, b), (b, a)):
                        if images[target] in probe.MISSING:
                            neighbors[images[target]].append([images[other], n])
            result[table] = dict(rows=len(planned), counts=dict(counts),
                                 missing={name: sorted(neighbors[name]) for name in probe.MISSING})
    return result


def run(root, wheel, out):
    require(all(digest(HERE / name) == pin for name, pin in PINS.items()), "Frozen helpers changed")
    base.authenticate_pycolmap(wheel)
    import numpy as np
    import pycolmap as pc
    require(sys.version_info[:3] == (3, 11, 16) and pc.__version__ == "3.13.0" and
            np.__version__ == "2.4.6" and not pc.has_cuda, "Incorrect CPU environment")
    source = root / "phase326-room-20261209-203629"
    proof = probe.authenticate_source(source)
    database = source / "training.db"
    names = base.split(HERE / "phase325_room_metadata_split.json")
    images, old, planned, skipped, counts = plan(database, names)
    features = probe.feature_digest(database)
    require(out.parent.resolve(strict=True) == root, "Expected fresh private results child")
    out.mkdir(mode=0o700)
    scratch = out / "scratch.db"
    candidate = out / "candidate-training.db"
    base.write_stage(out / "protocol.json", phase="475D", runner=digest(Path(__file__)), helpers=PINS,
                     source=proof, wheel=base.WHEEL_SHA256, preparation_manifest=base.MANIFEST_SHA256,
                     cpu_threads=3, seed=17, device="cpu", gpu=False, registered_and_omitted_train=255,
                     image_reads=0, heldout_reads=0, planned_pairs=planned, groups=counts, skipped=len(skipped),
                     feature_hashes=features)
    mask(database, scratch, skipped)
    verify(database, scratch, features, old, [], skipped)
    pc.set_random_seed(17)
    start = perf_counter()
    pc.match_exhaustive(str(scratch), matching_options=pc.FeatureMatchingOptions(num_threads=3, use_gpu=False),
                        pairing_options=pc.ExhaustivePairingOptions(block_size=32), device=pc.Device.cpu)
    elapsed = perf_counter() - start
    verify(database, scratch, features, old, planned, skipped)
    inventory = probe.combined_db(database, scratch, candidate, planned, names, features)
    verify(database, candidate, features, old, planned, [])
    new = support(np, scratch, candidate, planned, images)
    require(probe.authenticate_source(source) == proof and "mlx.core" not in sys.modules,
            "Original source or CPU environment changed")
    base.write_stage(out / "receipt.json", phase="475D", status="PASS", protocol_sha256=digest(out / "protocol.json"),
                     original_sha256=proof["post_mapping_sha256"], original_rows_preserved=1785, new_rows=2579,
                     candidate=candidate.name, candidate_sha256=digest(candidate), inventory=inventory,
                     new_support=new, scratch_only_exclusions=len(skipped), matching_seconds=elapsed,
                     mapper_launched=False, image_reads=0, heldout_reads=0)


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.update(OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "wheel", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(strict=True), args.wheel, args.out)

