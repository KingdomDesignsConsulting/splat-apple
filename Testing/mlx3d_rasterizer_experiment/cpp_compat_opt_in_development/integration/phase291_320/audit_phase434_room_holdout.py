"""Use disjoint training-camera subsets for source geometry and withheld validation."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
import json

import audit_phase431_room_geometry as earlier

np, require, primary = earlier.np, earlier.require, earlier.primary
seed, original = earlier.seed, earlier.original
SOURCE431 = "ecfa168680694f4a84a6b94a6a673394736b6df1946ce6468306c02255c0b5e5"
REPORT433 = "479cc840914ddc84e2437022a4c34ce3dcaf246322685961f3cf43389f3db25b"


def support(points, proxy, calib):
    grid = earlier.cells(points, proxy, calib)
    combined = (np.array(earlier.BASE) + np.array(grid)).tolist()
    return dict(new_cells=grid, combined_cells=combined, decision=original.compare(earlier.BASE, combined))


def sources(path, graph, data, proxy):
    poses, _, calib = data
    anchors = {i for i, pose in poses.items()
               if earlier.carrier.rotation_angle(proxy, pose) <= np.deg2rad(seed.ANCHOR_ANGLE)}
    require(len(poses) == 251 and len(anchors) == 12, "Unexpected training split")
    external = {i: pose for i, pose in poses.items() if i not in anchors}
    used = {v for edge in graph for v in edge}
    # Restrict both endpoints to external cameras before any edge screening.
    edges, raw, _ = seed.pair_edges(path, set(external), external, data[1], calib, proxy)
    unique = set(edges)
    require(len(unique) == len(edges), "Duplicate verified edge")
    counts, tracks = Counter(), []
    for vertices in earlier.components(unique):
        counts["components"] += 1
        if not used.isdisjoint(vertices):
            counts["shared_with_397"] += 1
            continue
        if len(set(i for i, _ in vertices)) != len(vertices):
            counts["conflicting_view"] += 1
            continue
        reason, point = earlier.fit(vertices, data)
        if point is None:
            counts[reason] += 1
            continue
        require(len(vertices) >= 2 and all(i in external for i, _ in vertices), "Invalid source cohort")
        counts["source_fit"] += 1
        tracks.append((vertices, point))
    require(sum(counts.values()) == 2*counts["components"], "Source accounting mismatch")
    summary = dict(source_cameras=len(external), holdout_cameras=len(anchors), verified_pair_counts=raw,
                   edge_sha256=original.edge_sha(unique), counts=dict(counts),
                   accepted_by_views=dict(Counter(str(len(v)) for v, _ in tracks)),
                   upper_bound=support([p for _, p in tracks], proxy, calib))
    return summary, tracks, anchors, used


def withheld_edges(path, data, tracks, anchors, used):
    poses, features, _ = data
    parents = {v: i for i, (group, _) in enumerate(tracks) for v in group}
    require(len(parents) == sum(len(group) for group, _ in tracks), "Reused source identity")
    links = defaultdict(set)
    owners = defaultdict(set)
    with closing(primary.legacy.open_db(path)) as db:
        query = "select pair_id, rows, cols, data from two_view_geometries where rows>0 order by pair_id"
        for pair, rows, cols, blob in db.execute(query):
            i, j = divmod(pair, seed.PAIR_RADIX)
            if i not in poses or j not in poses or (i in anchors) == (j in anchors):
                continue
            require(cols == 2, "Verified edge layout differs")
            pairs = np.frombuffer(blob, dtype="<u4").reshape(rows, cols)
            if i in anchors:
                i, j, pairs = j, i, pairs[:, ::-1]
            for x, y in pairs:
                src, dst = (i, int(x)), (j, int(y))
                if src not in parents or dst in used or features[j][1][y]:
                    continue
                number = parents[src]
                links[number].add((src, dst))
                owners[dst].add(number)
    return links, owners


def validation(path, data, proxy, tracks, anchors, used):
    links, owners = withheld_edges(path, data, tracks, anchors, used)
    counts, held, accepted, passed = Counter(), Counter(), [], []
    holdout_cells = np.zeros(16, dtype=int)
    for number, (group, point) in enumerate(tracks):
        edges = links.get(number, set())
        if not edges:
            counts["no_direct_match"] += 1
            continue
        targets = {dst for _, dst in edges}
        if any(len(owners[t]) != 1 for t in targets):
            counts["shared_holdout"] += 1
            continue
        if len({i for i, _ in targets}) != len(targets):
            counts["conflicting_view"] += 1
            continue
        checks = [earlier.residual(point, vertex, data) for vertex in targets]
        if not all(valid and error <= seed.MAX_ERR for valid, error in checks):
            counts["holdout_geometry_failed"] += 1
            continue
        require(len(group) + len(targets) >= 3, "Insufficient camera support")
        counts["validated"] += 1
        accepted.append(point)
        passed.extend(sorted(edges))
        for i, _ in targets:
            held[i] += 1
            _, ids = seed.raster_cells(point[None], data[0][i], data[2])
            holdout_cells += np.bincount(ids, minlength=16)
    require(sum(counts.values()) == len(tracks), "Missing held-out result")
    return dict(counts=dict(counts), direct_edges=sum(map(len, links.values())),
                distinct_holdout_observations=len(owners), accepted_direct_edges=len(passed),
                accepted_direct_sha256=original.edge_sha(passed), accepted_holdout_cameras=len(held),
                accepted_holdout_observations=sum(held.values()),
                observations_per_camera=sorted(held[i] for i in anchors),
                holdout_projection_cells=holdout_cells.reshape(4, 4).tolist(),
                support=support(accepted, proxy, data[2]))


def run(args):
    primary.identify(Path(earlier.__file__), SOURCE431)
    primary.identify(args.history, REPORT433)
    past = primary.read(args.history)
    require(past["phase"] == 433 and past["stage"] == "ANALYSIS" and not past["sensitivity"]["robust"]
            and past["source_sha256"] == SOURCE431 and past["expanded"]["cells"] == earlier.BASE
            and past["leave_one_out"]["decision"]["disposition"] == "INSUFFICIENT",
            "Expected the closed Phase 433 sensitivity history")
    earlier.authenticate(args)
    _, frozen, *_ = primary.frozen_inputs(args.work, args.manifest)
    source = Path(__file__)
    result = dict(phase=args.phase, phase433_sha256=REPORT433, source_sha256=primary.digest(source),
                  phase431_source_sha256=SOURCE431, role_image_reads=dict(train=0, dev=0, final=0),
                  map_writes=0, descriptor_blob_reads=0, development_pose_scores=0,
                  runtime=dict(numpy=np.__version__, pycolmap=primary.pycolmap.__version__,
                               wheel_sha256=primary.legacy.WHEEL_SHA))
    db = args.work / "training.db"
    try:
        if args.preflight_only:
            return dict(result, stage="PREFLIGHT", source_fit_started=False)
        if args.phase == 435:
            require(args.previous and args.previous_sha256, "Reviewed Phase 434 required")
            primary.identify(args.previous, args.previous_sha256)
            previous = primary.read(args.previous)
            require(previous["phase"] == 434 and previous["stage"] == "SOURCE_SCREEN" and
                    previous["source_sha256"] == result["source_sha256"] and previous["phase433_sha256"] == REPORT433,
                    "Wrong predecessor or source")
            result["previous_sha256"] = args.previous_sha256
        _, graph, data, proxy, _ = earlier.geometry(args)
        summary, tracks, anchors, used = sources(db, graph, data, proxy)
        if args.phase == 434:
            return dict(result, stage="SOURCE_SCREEN", source=summary)
        require(previous["source"] == summary, "Previously screened source changed")
        evaluation = validation(db, data, proxy, tracks, anchors, used)
        require(evaluation["support"]["decision"]["off_cell_gain"] <=
                summary["upper_bound"]["decision"]["off_cell_gain"], "Holdout expanded its own source")
        primary.identify(args.previous, args.previous_sha256)
        return dict(result, stage="HOLDOUT", source=summary, validation=evaluation)
    finally:
        for path, expected in frozen.items():
            primary.identify(path, expected)
        primary.identify(source, result["source_sha256"])
        primary.identify(Path(earlier.__file__), SOURCE431)
        primary.identify(args.history, REPORT433)
        primary.identify(args.parent, original.PARENT_SHA)
        primary.identify(args.receipt, earlier.GRAPH_REPORT)
        primary.identify(args.manifest, primary.legacy.SPLIT_SHA)
        primary.identify(args.wheel, primary.legacy.WHEEL_SHA)
        wal = db.with_name("training.db-wal")
        require(not wal.exists() or wal.stat().st_size == 0, "Unexpected training WAL bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, choices=(434, 435), required=True)
    for key in ("work", "manifest", "parent", "receipt", "history", "wheel"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--previous-sha256")
    parser.add_argument("--preflight-only", action="store_true")
    print(json.dumps(run(parser.parse_args()), sort_keys=True, indent=2, allow_nan=False))
