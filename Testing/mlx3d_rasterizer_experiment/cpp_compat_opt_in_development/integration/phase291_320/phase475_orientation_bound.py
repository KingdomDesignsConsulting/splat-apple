"""Necessary pairwise orientation compatibility under one global proper similarity."""
from itertools import combinations
from math import acos, degrees
from pathlib import Path
import argparse
import json

import numpy as np

import merge_phase326_room_submaps as gate

def largest(pool, adjacency):
    best = ()
    def search(selected, remaining):
        nonlocal best
        if len(selected) > len(best):
            best = selected
        while len(selected) + len(remaining) > len(best):
            first, *rest = remaining
            search(selected + (first,), [j for j in rest if adjacency[first, j]])
            remaining = rest
    search((), pool)
    return best


def bound(root, wheel):
    gate.original.authenticate_pycolmap(wheel)
    import pycolmap as pc
    run = root / "phase326-room-20261209-203629"
    gate.authenticate_source(run)
    a, b = (pc.Reconstruction(str(run / "models" / str(i))) for i in (0, 1))
    shared = sorted(set(a.reg_image_ids()) & set(b.reg_image_ids()))
    gate.require(len(shared) == 20, "Unexpected shared set")
    required, counts = [], []
    for key in shared:
        x, y = a.image(key), b.image(key)
        gate.require(x.name == y.name, "Wrong role")
        required.append(x.cam_from_world().rotation.matrix().T @ y.cam_from_world().rotation.matrix())
        counts.append(sum(u.has_point3D() and v.has_point3D()
                          for u, v in zip(x.points2D, y.points2D, strict=True)))
    # If both camera errors are <=5 degrees their votes lie <=10 degrees apart on SO(3).
    pairs = np.zeros((20,20))
    for i, j in combinations(range(20), 2):
        cosine = (np.trace(required[i].T @ required[j])-1)/2
        pairs[i,j] = pairs[j,i] = degrees(acos(float(np.clip(cosine,-1,1))))
    limit = 2 * gate.MAX_ANGLE_DEG
    graph = pairs <= limit + 1e-8
    eligible = [i for i,n in enumerate(counts) if n >= gate.MIN_FEATURES]
    all_best, best = largest(list(range(20)), graph), largest(eligible, graph)
    return dict(phase="475C", test="necessary_orientation_compatibility", threshold=limit,
                tolerance_deg=1e-8, counts=counts, pair_degrees=pairs.tolist(),
                max_clique_all=len(all_best), max_clique_eligible=len(best),
                witness_eligible=best, needed=gate.MIN_SHARED, image_reads=0,
                impossible=len(best) < gate.MIN_SHARED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("x") as stream:
        json.dump(bound(args.root, args.wheel), stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(gate.original.digest(args.out))

