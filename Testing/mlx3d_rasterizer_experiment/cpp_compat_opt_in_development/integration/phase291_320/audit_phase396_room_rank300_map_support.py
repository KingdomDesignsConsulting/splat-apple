"""Read only Room geometry and verified training pairs, emitting anonymous support counts."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path

import localize_phase391_room_dev as primary
from localize_phase396_room_rank194 import bracket_pose, center, rotation_angle

np, legacy = primary.np, primary.legacy
ANCHOR_ANGLE = 25.
MIN_PARALLAX = 1.5
MAX_ERR = 2.
PAIR_RADIX = 2_147_483_647


def project(xyz, matrix, calibration):
    camera = xyz @ matrix[:, :3].T + matrix[:, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = camera[:, :2] / camera[:, 2, None] * calibration[:2] + calibration[2:]
    return camera[:, 2], xy


def raster_cells(xyz, matrix, calibration):
    depth, xy = project(xyz, matrix, calibration)
    size = np.asarray(primary.SIZE)
    accepted = (depth > 0) & (xy >= 0).all(axis=1) & (xy < size).all(axis=1)
    cells = np.floor(4*xy[accepted]/size).astype(int)
    return accepted, cells[:, 1]*4 + cells[:, 0]


def rays(xy, matrix, calibration):
    unit_plane = np.column_stack(((xy-calibration[2:])/calibration[:2], np.ones(len(xy))))
    world = unit_plane @ matrix[:, :3]
    return world / np.linalg.norm(world, axis=1)[:, None]


def pair_edges(db_path, anchors, matrices, features, calibration, proxy):
    counts = Counter(dict(verified_nonempty_pairs=0, rows=0, both_untracked=0, angle_ge_1_5=0,
                          finite_positive_2px=0, inside_proxy=0))
    edges, cells = [], defaultdict(set)
    with closing(legacy.open_db(db_path)) as db:
        query = "select pair_id, rows, cols, data from two_view_geometries where rows>0 order by pair_id"
        for pair, n_rows, cols, blob in db.execute(query):
            i, j = divmod(pair, PAIR_RADIX)
            if i not in matrices or j not in matrices or not ({i, j} & anchors):
                continue
            counts.update(verified_nonempty_pairs=1, rows=n_rows)
            primary.require(cols == 2, "Expected verified two-view feature rows")
            ids = np.frombuffer(blob, dtype="<u4").reshape(n_rows, cols)
            xi, ti = features[i]
            xj, tj = features[j]
            ids = ids[~ti[ids[:, 0]] & ~tj[ids[:, 1]]]
            counts["both_untracked"] += len(ids)
            x, y = xi[ids[:, 0]], xj[ids[:, 1]]
            p, q = matrices[i], matrices[j]
            a, b = rays(x, p, calibration), rays(y, q, calibration)
            dot = np.clip((a*b).sum(axis=1), -1, 1)
            margin = np.cos(np.deg2rad(MIN_PARALLAX))
            enough = np.abs(dot) <= margin
            counts["angle_ge_1_5"] += int(enough.sum())
            if not enough.any():
                continue
            a, b, dot, ids, x, y = [item[enough] for item in (a, b, dot, ids, x, y)]
            ci, cj = center(p), center(q)
            baseline = cj-ci
            da, dbv = a @ baseline, b @ baseline
            det = 1-dot**2
            sa, sb = (da-dot*dbv)/det, (dot*da-dbv)/det
            xyz = (ci+a*sa[:, None] + cj+b*sb[:, None])*.5
            zi, xh = project(xyz, p, calibration)
            zj, yh = project(xyz, q, calibration)
            accepted = (np.isfinite(xyz).all(axis=1) & (sa > 0) & (sb > 0) & (zi > 0) & (zj > 0) &
                        (np.linalg.norm(xh-x, axis=1) <= MAX_ERR) & (np.linalg.norm(yh-y, axis=1) <= MAX_ERR))
            counts["finite_positive_2px"] += int(accepted.sum())
            ids = ids[accepted]
            edges.extend(((i, int(u)), (j, int(v))) for u, v in ids)
            in_raster, grid_cells = raster_cells(xyz[accepted], proxy, calibration)
            counts["inside_proxy"] += int(in_raster.sum())
            for (u, v), cell in zip(ids[in_raster], grid_cells, strict=True):
                for image_id, feature_id in ((i, u), (j, v)):
                    if image_id in anchors:
                        cells[int(cell)].add((image_id, int(feature_id)))
    return edges, dict(counts), {key: len(value) for key, value in sorted(cells.items())}


def component_tracks(edges, anchors, matrices, features, calibration, proxy):
    parents = {}

    def root(key):
        parents.setdefault(key, key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for left, right in edges:
        first, second = sorted((root(left), root(right)))
        parents[second] = first
    groups = defaultdict(list)
    for key in sorted(parents):
        groups[root(key)].append(key)

    counts, supported = Counter(components=len(groups)), []
    for track in groups.values():
        ids = {image_id for image_id, _ in track}
        if len(ids) != len(track):
            counts["conflicting_view"] += 1
            continue
        if len(ids) < 3:
            counts["two_view_only"] += 1
            continue
        counts["three_plus_views"] += 1
        primary.require(bool(ids & anchors), "Track component lost anchor identity")
        positions, directions = [], []
        for image_id, index in track:
            matrix = matrices[image_id]
            positions.append(center(matrix))
            directions.append(rays(features[image_id][0][index:index+1], matrix, calibration)[0])
        q = np.asarray(directions)
        orthogonal = np.eye(3) - np.einsum("ni,nj->nij", q, q)
        system = orthogonal.sum(axis=0)
        eigenvalues = np.linalg.eigvalsh(system)
        if eigenvalues[0] <= eigenvalues[-1]*1e-6:
            counts["ill_conditioned"] += 1
            continue
        xyz = np.linalg.solve(system, np.einsum("nij,nj->i", orthogonal, np.asarray(positions)))[None, :]
        for image_id, index in track:
            z, xy = project(xyz, matrices[image_id], calibration)
            if z[0] <= 0 or not np.isfinite(xy).all() or np.linalg.norm(xy[0]-features[image_id][0][index]) > MAX_ERR:
                counts["nonpositive_or_above_2px"] += 1
                break
        else:
            counts["distinct_tracks_geometric_pass"] += 1
            in_raster, _ = raster_cells(xyz, proxy, calibration)
            if in_raster[0]:
                supported.append(xyz[0])
    _, cells = raster_cells(np.asarray(supported).reshape(-1, 3), proxy, calibration)
    counts["distinct_tracks_inside_proxy"] = len(supported)
    return dict(counts), np.bincount(cells, minlength=16).reshape(4, 4).tolist()


def run(work, manifest):
    model, frozen, _, positions, registered, _, _ = primary.frozen_inputs(work, manifest)
    recon = primary.pycolmap.Reconstruction(str(model))
    images = recon.images
    primary.require(sorted(image.name for image in images.values()) == registered,
                    "Rank 300 support audit has unexpected camera registration")
    calibration = next(iter(recon.cameras.values())).params
    matrices = {image_id: image.cam_from_world().matrix() for image_id, image in images.items()}
    proxy, bracket = bracket_pose(300, {im.name: matrices[i] for i, im in images.items()}, positions)
    max_angle = np.deg2rad(ANCHOR_ANGLE)
    anchors = {image_id for image_id, mat in matrices.items() if rotation_angle(proxy, mat) <= max_angle}
    features = {image_id: (np.array([point.xy for point in im.points2D]),
                           np.array([point.has_point3D() for point in im.points2D], dtype=bool))
                for image_id, im in images.items()}
    try:
        edges, pairs, features_by_cell = pair_edges(work/"training.db", anchors, matrices, features, calibration, proxy)
        tracks, hist = component_tracks(edges, anchors, matrices, features, calibration, proxy)
        return dict(phase=396, audit="training_geometry_only", rank=300, anchor_count=len(anchors),
                    training_bracket_ranks=bracket, pair_counts=pairs, pair_anchor_features_by_cell=features_by_cell,
                    track_counts=tracks, track_projection_cells=hist,
                    source_train_pixels=0, development_pixels=0, final_pixels=0)
    finally:
        for path, expected in frozen.items():
            primary.identify(path, expected)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--manifest", type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(run(args.work, args.manifest), indent=2, sort_keys=True, allow_nan=False))
