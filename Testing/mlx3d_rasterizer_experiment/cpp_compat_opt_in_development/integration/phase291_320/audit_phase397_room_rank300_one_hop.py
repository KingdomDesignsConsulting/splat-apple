"""Test one-hop verified feature tracks in scratch RAM against the Room map."""

import argparse
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path

import audit_phase396_room_rank300_map_support as seed
import localize_phase391_room_dev as primary
import localize_phase396_room_rank194 as carrier

legacy, np, require = primary.legacy, primary.np, primary.require
SEAM_SHA = "696d106224e93d682fac90010012ad0a06d89c06beb1d0a43f09cf6fff9d11f5"
CARRIER_SHA = "260992ea9ba1c90ffd132d8a09f61be002580b4d702b7cdfecdd6290c4b71c7a"
PARENT_SHA = "e92bcf738884651d1a1b4afd4206c2b92cb8319de43605f9b6722290c6200415"
STRONG_SHA = "675d7aa9df5a238bf4ec652a587c5dc40d54ac0bd27c8bcde5145f6614aa90f6"
ONE_HOP_SHA = "52f8f6b085877391ad788ad0f32ed3ccab1790494b54ca8e5ce95c6336574958"
BASELINE_CELLS = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 9]]
MIN_OFF_CELL_GAIN = 15
MIN_SUPPORTED_CELLS = 3
MIN_TRACKS_PER_CELL = 5


def one_hop(db_path, features, strong_edges):
    """Only seed vertices qualify a verified edge. New vertices never qualify one."""
    source_ids = defaultdict(set)
    for edge in strong_edges:
        for image, keypoint in edge:
            source_ids[image].add(keypoint)
    by_image = {i: np.asarray(sorted(v), dtype=np.uint32) for i, v in source_ids.items()}
    added = set()
    with closing(legacy.open_db(db_path)) as db:
        for pair, rows, cols, blob in db.execute(
                "select pair_id, rows, cols, data from two_view_geometries where rows>0 order by pair_id"):
            left, right = divmod(pair, seed.PAIR_RADIX)
            if left not in features or right not in features:
                continue
            if left not in by_image and right not in by_image:
                continue
            require(cols == 2, "Unexpected verified feature-pair layout")
            matches = np.frombuffer(blob, dtype="<u4").reshape(rows, cols)
            matches = matches[~features[left][1][matches[:, 0]] & ~features[right][1][matches[:, 1]]]
            incident = np.zeros(len(matches), dtype=bool)
            if left in by_image:
                incident |= np.isin(matches[:, 0], by_image[left])
            if right in by_image:
                incident |= np.isin(matches[:, 1], by_image[right])
            added.update(((left, int(u)), (right, int(v))) for u, v in matches[incident])
    return added - strong_edges, sum(map(len, by_image.values())), len(by_image)


def edge_sha(edges):
    return sha256(json.dumps(sorted(edges), separators=(",", ":")).encode()).hexdigest()


def compare(baseline, expanded):
    original = np.asarray(baseline).ravel()
    new = np.asarray(expanded).ravel()
    off_cell_gain = int(new[:-1].sum()-original[:-1].sum())
    supported = [int(cell) for cell in np.flatnonzero(new[:-1] >= MIN_TRACKS_PER_CELL)]
    supportive = off_cell_gain >= MIN_OFF_CELL_GAIN and len(supported) >= MIN_SUPPORTED_CELLS
    return dict(disposition="SUPPORTIVE" if supportive else "INSUFFICIENT", off_cell_gain=off_cell_gain,
                baseline_off_cell_tracks=int(original[:-1].sum()), expanded_off_cell_tracks=int(new[:-1].sum()),
                off_cells_at_minimum=supported)


def run(work, manifest, parent_path, preflight):
    primary.identify(Path(seed.__file__), SEAM_SHA)
    primary.identify(Path(carrier.__file__), CARRIER_SHA)
    primary.identify(parent_path, PARENT_SHA)
    require(primary.pycolmap.__version__ == "3.13.0" and np.__version__ == "2.4.6", "CPU runtime pin differs")
    parent = primary.read(parent_path)
    m, frozen, roles, positions, registered, _, prior = primary.frozen_inputs(work, manifest)
    require(parent["phase"] == 396 and parent["phase396_rank194_pass"] and len(parent["poses"]) == 14 and
            {positions[name] for name in parent["rejected"]} == {300} and parent["final_reads"] == 0 and
            parent["map_files_sha256"] == prior["original_map_sha256"] and
            parent["database_sha256"] == prior["db_sha256_after_mapping"], "Room parent status or map identity differs")
    recon = primary.pycolmap.Reconstruction(str(m))
    images = recon.images
    db_path = work / "training.db"
    try:
        with closing(legacy.open_db(db_path)) as db:
            camera, readback = primary.audit_geometry(recon, db, roles["train"], registered, prior["count_contract"])
            require(readback == parent["map_audit"], "Room map or verified pair counts differ")
        matrices = {i: image.cam_from_world().matrix() for i, image in images.items()}
        proxy, bracket = carrier.bracket_pose(300, {image.name: matrices[i] for i, image in images.items()}, positions)
        anchors = {i for i, mat in matrices.items()
                   if carrier.rotation_angle(proxy, mat) <= np.deg2rad(seed.ANCHOR_ANGLE)}
        features = {i: (np.array([pt.xy for pt in image.points2D]),
                        np.array([pt.has_point3D() for pt in image.points2D], dtype=bool)) for i, image in images.items()}
        seed_edges, seed_pairs, _ = seed.pair_edges(db_path, anchors, matrices, features, camera.params, proxy)
        original_edges = set(seed_edges)
        added, node_count, image_count = one_hop(db_path, features, original_edges)
        require(bracket == [299, 301] and len(anchors) == 12 and len(original_edges) == len(seed_edges) == 985 and
                (node_count, image_count, len(added)) == (1810, 35, 2812), "Frozen one-hop source graph differs")
        require(edge_sha(original_edges) == STRONG_SHA and edge_sha(added) == ONE_HOP_SHA,
                "Frozen image and feature edge identities differ")
        xyz = np.array([point.xyz for point in recon.points3D.values()])
        _, cells = seed.raster_cells(xyz, proxy, camera.params)
        occupancy = np.bincount(cells, minlength=16)
        require(int(occupancy.sum()) == 1619 and int(occupancy.argmax()) == 15 and occupancy[15] == 1500,
                "Frozen bracket-proxy reference support differs")
        result = dict(phase=397, rank=300, bracket=bracket, anchor_count=len(anchors),
                      map_proxy_cells=occupancy.reshape(4, 4).tolist(), strong_pair_counts=seed_pairs,
                      strong_edges=len(original_edges), strong_edge_sha256=STRONG_SHA,
                      added_edges=len(added), added_edge_sha256=ONE_HOP_SHA,
                      role_image_reads={role: 0 for role in ("train", "dev", "final")})
        if preflight:
            return dict(result, stage="PREFLIGHT", expanded_fit_started=False)
        baseline_counts, baseline_cells = seed.component_tracks(sorted(original_edges), anchors, matrices,
                                                               features, camera.params, proxy)
        require(baseline_cells == BASELINE_CELLS and baseline_counts["distinct_tracks_geometric_pass"] == 14,
                "Strong-edge-only scratch comparator differs")
        expanded_counts, expanded_cells = seed.component_tracks(sorted(original_edges | added), anchors, matrices,
                                                               features, camera.params, proxy)
        return dict(result, stage="FEASIBILITY", baseline=dict(counts=baseline_counts, cells=baseline_cells),
                    one_hop=dict(counts=expanded_counts, cells=expanded_cells),
                    decision=compare(baseline_cells, expanded_cells))
    finally:
        for path, expected in frozen.items():
            primary.identify(path, expected)
        primary.identify(parent_path, PARENT_SHA)
        wal = db_path.with_name(db_path.name+"-wal")
        require(not wal.exists() or wal.stat().st_size == 0, "Frozen database gained WAL bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.work, args.manifest, args.parent, args.preflight_only),
                     indent=2, sort_keys=True, allow_nan=False))
