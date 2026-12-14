"""Aggregate only. Frozen training geometry and verified feature pairs, no images."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import audit_phase397_room_rank300_one_hop as original

primary, seed, carrier = original.primary, original.seed, original.carrier
np, require = original.np, original.require
GRAPH_SOURCE = "d51d106da06b4756acc9f0ed2da3041412376d0ef41eb7dfc0885f56e1c71024"
GRAPH_REPORT = "e153bea72d1bc1c1a73cdd91c3413bd4ee3c29303d986cb964fc6b9285b4b76f"
PRIMARY_SOURCE = "75d0cb78f951e510281a73f187f80ea10c9b1d98841007ef06e0e24cfc1aa98e"
BASE = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 9], [0, 2, 3, 32]]


def authenticate(args):
    primary.identify(Path(original.__file__), GRAPH_SOURCE)
    primary.identify(Path(primary.__file__), PRIMARY_SOURCE)
    primary.identify(Path(carrier.earlier.__file__), carrier.PARENT_SOURCE_SHA)
    primary.identify(Path(carrier.earlier.earlier.__file__), carrier.earlier.PARENT_SOURCE_SHA)
    primary.identify(args.receipt, GRAPH_REPORT)
    primary.identify(args.wheel, primary.legacy.WHEEL_SHA)
    binary = Path(primary.pycolmap._core.__file__)
    with ZipFile(args.wheel) as archive:
        primary.identify(binary, sha256(archive.read("pycolmap/" + binary.name)).hexdigest())
    require(sys.version_info[:2] == (3, 11) and np.__version__ == "2.4.6" and
            primary.pycolmap.__version__ == "3.13.0", "Phase 397 CPU environment differs")
    report = primary.read(args.receipt)
    proof = original.run(args.work, args.manifest, args.parent, True)
    require(not proof["expanded_fit_started"] and report["phase"] == 397 and
            report["stage"] == "FEASIBILITY" and report["one_hop"]["cells"] == BASE and
            report["decision"] == original.compare(original.BASELINE_CELLS, BASE) and
            all(value == report[key] for key, value in proof.items() if key not in ("stage", "expanded_fit_started")),
            "Phase 397 history differs")
    return report


def geometry(args):
    model, frozen, _, positions, registered, _, _ = primary.frozen_inputs(args.work, args.manifest)
    recon = primary.pycolmap.Reconstruction(str(model))
    images = recon.images
    poses = {k: image.cam_from_world().matrix() for k, image in images.items()}
    names = {im.name: poses[k] for k, im in images.items()}
    require(sorted(names) == registered, "Unexpected training cohort")
    calib = next(iter(recon.cameras.values())).params
    proxy, bracket = carrier.bracket_pose(300, names, positions)
    anchors = {k for k, mat in poses.items()
               if carrier.rotation_angle(proxy, mat) <= np.deg2rad(seed.ANCHOR_ANGLE)}
    features = {i: (np.array([pt.xy for pt in image.points2D]),
                    np.array([pt.has_point3D() for pt in image.points2D], dtype=bool))
                for i, image in images.items()}
    db = args.work / "training.db"
    edges, _, _ = seed.pair_edges(db, anchors, poses, features, calib, proxy)
    strong = set(edges)
    added, _, _ = original.one_hop(db, features, strong)
    require(bracket == [299, 301] and len(anchors) == 12 and original.edge_sha(strong) == original.STRONG_SHA
            and original.edge_sha(added) == original.ONE_HOP_SHA, "Graph identity changed")
    by_rank = {positions[name]: pose for name, pose in names.items()}
    return strong, strong | added, (poses, features, calib), proxy, by_rank


def components(edges):
    adjacency = defaultdict(set)
    for a, b in edges:
        adjacency[a].add(b)
        adjacency[b].add(a)
    unseen = set(adjacency)
    for root in sorted(adjacency):
        if root not in unseen:
            continue
        unseen.remove(root)
        track = [root]
        for vertex in track:
            for other in sorted(adjacency[vertex] & unseen):
                unseen.remove(other)
                track.append(other)
        yield tuple(sorted(track))


def residual(xyz, vertex, data):
    poses, features, calib = data
    image, row = vertex
    depth, xy = seed.project(xyz[None], poses[image], calib)
    error = np.linalg.norm(xy[0] - features[image][0][row])
    return bool(depth[0] > 0 and np.isfinite(xy).all() and np.isfinite(error)), float(error)


def fit(track, data):
    poses, features, calib = data
    origins = np.array([carrier.center(poses[i]) for i, _ in track])
    rays = np.array([seed.rays(features[i][0][r:r+1], poses[i], calib)[0] for i, r in track])
    rows = np.eye(3) - np.einsum("ni,nj->nij", rays, rays)
    system = rows.sum(axis=0)
    eig = np.linalg.eigvalsh(system)
    if eig[0] <= eig[-1] * 1e-6:
        return "ill_conditioned", None
    xyz = np.linalg.solve(system, np.einsum("nij,nj->i", rows, origins))
    if not np.isfinite(xyz).all():
        return "nonfinite", None
    errors = [residual(xyz, v, data) for v in track]
    if not all(valid for valid, _ in errors):
        return "invalid_projection", None
    n = sum(err > seed.MAX_ERR for _, err in errors)
    return ("one_above_limit" if n == 1 else "multiple_above_limit", None) if n else ("pass", xyz)


def cells(points, proxy, calib):
    _, ids = seed.raster_cells(np.asarray(points).reshape(-1, 3), proxy, calib)
    return np.bincount(ids, minlength=16).reshape(4, 4).tolist()


def inventory(edges, strong, data, proxy, expected):
    counts = Counter()
    distribution = defaultdict(Counter)
    points, eligible = [], []
    for track in components(edges):
        counts["components"] += 1
        vertices = set(track)
        require(any(a in vertices and b in vertices for a, b in strong), "Missing strong edge")
        if len({i for i, _ in track}) != len(track):
            counts["conflicting_view"] += 1
            continue
        if len(track) < 3:
            counts["two_view_only"] += 1
            continue
        counts["three_plus_views"] += 1
        reason, xyz = fit(track, data)
        distribution[str(len(track))][reason] += 1
        if reason == "pass":
            points.append(xyz)
        else:
            counts["ill_conditioned" if reason == "ill_conditioned" else "nonpositive_or_above_2px"] += 1
            if len(track) >= 4:
                eligible.append(track)
    grid = cells(points, proxy, data[2])
    counts["distinct_tracks_geometric_pass"] = len(points)
    counts["distinct_tracks_inside_proxy"] = sum(map(sum, grid))
    require(dict(counts) == expected["counts"] and grid == expected["cells"], "Phase 397 comparator drift")
    return points, eligible, dict(counts=dict(counts), cells=grid, by_views=dict(distribution),
                                  rejected_four_plus=len(eligible))


def recover(rejected, strong, edges, data):
    recovered = []
    stats = Counter()
    for track in rejected:
        eligible = []
        vertices = set(track)
        local = {(a, b) for a, b in edges if a in vertices and b in vertices}
        for removed in track:
            kept = tuple(x for x in track if x != removed)
            kept_edges = {edge for edge in local if removed not in edge}
            if not kept_edges & strong or list(components(kept_edges)) != [kept]:
                stats["dropped_connectivity_or_strong_edge"] += 1
                continue
            reason, xyz = fit(kept, data)
            if reason != "pass":
                stats["refit_rejected"] += 1
                continue
            valid, error = residual(xyz, removed, data)
            if not valid or error <= seed.MAX_ERR:
                stats["unproven_omission"] += 1
                continue
            eligible.append(xyz)
        if len(eligible) == 1:
            stats["unique"] += 1
            recovered.append(eligible[0])
        elif eligible:
            stats["ambiguous"] += 1
        else:
            stats["none"] += 1
    require(sum(stats[k] for k in ("unique", "ambiguous", "none")) == len(rejected),
            "Unaccounted rejected component")
    return recovered, dict(stats)


def sensitivity(points, extra, by_rank, calib):
    pair = {"left": by_rank[299], "right": by_rank[301]}
    matrices = [carrier.bracket_pose(rank, pair, {"left": 0, "right": 4})[0] for rank in (1, 2, 3)]
    summaries, labels = [], []
    for weight, proxy in zip((.25, .5, .75), matrices, strict=True):
        baseline = cells(points, proxy, calib)
        expanded = cells(points + extra, proxy, calib)
        summaries.append(dict(weight=weight, baseline=baseline, expanded=expanded,
                              decision=original.compare(baseline, expanded)))
        mask, ids = seed.raster_cells(np.array(points + extra).reshape(-1, 3), proxy, calib)
        label = np.full(len(mask), -1, dtype=int)
        label[mask] = ids
        labels.append(label)
    consistent = (labels[0] == labels[1]) & (labels[1] == labels[2]) & (labels[1] >= 0)

    def stable(length):
        ids = labels[1][:length][consistent[:length]]
        return np.bincount(ids, minlength=16).reshape(4, 4).tolist()

    baseline, expanded = stable(len(points)), stable(len(points) + len(extra))
    decision = original.compare(baseline, expanded)
    require(summaries[1]["baseline"] == BASE, "Bracket interpolation changed")
    robust = all(s["decision"]["disposition"] == "SUPPORTIVE" for s in summaries)
    return dict(brackets=summaries, stable_baseline=baseline, stable_expanded=expanded, stable_decision=decision,
                robust=robust and decision["disposition"] == "SUPPORTIVE")


def analyze(args, report):
    strong, graph, data, proxy, by_rank = geometry(args)
    _, _, baseline = inventory(strong, strong, data, proxy, report["baseline"])
    points, rejected, expanded = inventory(graph, strong, data, proxy, report["one_hop"])
    result = dict(strong=baseline, expanded=expanded)
    if args.phase >= 432:
        extra, stats = recover(rejected, strong, graph, data)
        grid = cells(points + extra, proxy, data[2])
        result["leave_one_out"] = dict(counts=stats, cells=grid, decision=original.compare(BASE, grid))
        if args.phase == 433:
            result["sensitivity"] = sensitivity(points, extra, by_rank, data[2])
            require(result["sensitivity"]["brackets"][1]["expanded"] == grid, "Center bracket changed")
    return result


def run(args):
    report = authenticate(args)
    _, frozen, *_ = primary.frozen_inputs(args.work, args.manifest)
    try:
        result = dict(phase=args.phase, source_sha256=primary.digest(Path(__file__)), phase397_sha256=GRAPH_REPORT,
                      strong_sha256=original.STRONG_SHA, added_sha256=original.ONE_HOP_SHA,
                      role_image_reads=dict(train=0, dev=0, final=0), map_writes=0, development_pose_scores=0,
                      runtime=dict(python=sys.version.split()[0], numpy=np.__version__,
                                   pycolmap=primary.pycolmap.__version__, wheel_sha256=primary.legacy.WHEEL_SHA))
        if args.preflight_only:
            return dict(result, stage="PREFLIGHT", component_fits=False)
        if args.phase > 431:
            require(args.previous and args.previous_sha256, "Require a reviewed predecessor")
            primary.identify(args.previous, args.previous_sha256)
            predecessor = primary.read(args.previous)
            result["previous_sha256"] = args.previous_sha256
            require(predecessor["phase"] == args.phase-1 and predecessor["stage"] == "ANALYSIS" and
                    predecessor["source_sha256"] == result["source_sha256"], "Predecessor provenance differs")
        analysis = analyze(args, report)
        if args.phase > 431:
            keys = ("strong", "expanded") if args.phase == 432 else ("strong", "expanded", "leave_one_out")
            require(all(analysis[k] == predecessor[k] for k in keys), "Predecessor counts changed")
            primary.identify(args.previous, args.previous_sha256)
        return dict(result, stage="ANALYSIS", **analysis)
    finally:
        for path, expected in frozen.items():
            primary.identify(path, expected)
        primary.identify(args.parent, original.PARENT_SHA)
        primary.identify(args.receipt, GRAPH_REPORT)
        primary.identify(args.manifest, primary.legacy.SPLIT_SHA)
        primary.identify(args.wheel, primary.legacy.WHEEL_SHA)
        wal = args.work / "training.db-wal"
        require(not wal.exists() or wal.stat().st_size == 0, "Database gained WAL bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, choices=(431, 432, 433), required=True)
    for key in ("work", "manifest", "parent", "receipt", "wheel"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--previous-sha256")
    parser.add_argument("--preflight-only", action="store_true")
    print(json.dumps(run(parser.parse_args()), sort_keys=True, indent=2, allow_nan=False))
