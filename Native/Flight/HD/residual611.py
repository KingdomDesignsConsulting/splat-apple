"""Aggregate CPU error audit on 51 training cameras per scene.

Run with --out NEW_PRIVATE_FOLDER in the pinned Flight Python environment.
Requires NumPy, SciPy, Pillow, Clang, P571 selected models and pixel hashes,
the P566 training pyramid and the registered maps used by Flight/fit.py.
The base saw all 255 cameras. These 51 were excluded from post-fit updates.
No images, point coordinates, camera identifiers or per-view results are exported.
"""
import argparse
import os
from pathlib import Path
import sys
from hashlib import sha256

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "FlightTrain"))
import variants as v
import transfer
import numpy as np
from scipy.spatial import cKDTree

SELECTED = "e9ed6a5335a8b43dea111ab428e59bf4088e6761eec4b160f34b65aef5ace6f8"
TRANSFER = "d5e7560d7cef5cec34c2f00c51140ddfb6c1608d40649e3ec9e26086367bcf3e"
LUMA = np.array([.2126, .7152, .0722])


def masks(lum, pred, energy, landmarks, pose):
    # Classify at one fixed sample in each 8x8 block. A sparse support gap is
    # not a missing surface and does not imply the foreground is at that depth.
    y, x = np.mgrid[4:576:8, 4:1024:8]
    uv, z = v.fit.project(landmarks, pose)
    ok = (z > .04) & (uv >= 0).all(1) & (uv < [1024, 576]).all(1)
    v.check(ok.sum() >= 3, "Insufficient registered tracks")
    dist, neighbors = cKDTree(uv[ok]).query(np.stack([x,y], axis=-1), k=3)
    near = z[ok][neighbors]
    gap = dist[:,:,2] > 12
    jump = (np.ptp(near, axis=-1) >= .1*near.min(-1)) & ~gap

    def spread(mask):
        return mask.repeat(8, axis=0).repeat(8, axis=1)

    grad = np.hypot(*np.gradient(lum))
    return dict(all=np.ones_like(lum, bool), edges=grad>.06, flat=grad<.01,
                gap=spread(gap), depthjump=spread(jump), smoothsupport=spread(~(jump|gap)),
                error10=energy>.01, high=lum>.8, dark=lum<.15, under=pred<lum-.08,
                over=pred>lum+.08, edge_gap=spread(gap)&(grad>.06))


def evaluate(info, folder, renderer):
    scene = info["scene"]
    source = folder / (scene + ".bin")
    v.check(scene in ("room", "kitchen") and v.digest(source)==info["binary"], "Unexpected input")
    data = np.fromfile(source, "<f4").reshape(v.N, 16)
    poses, frames, _ = transfer.grid(scene)
    xyz, _, _, tracks, _ = v.fit.load(scene, False)
    sums, counts = {}, {}
    cells = np.zeros((9,16))
    for i, expected in zip(v.HELD, info["pixels"], strict=True):
        pose = poses[i]
        rgb, _ = v.ablate.raster(renderer, data, 1024, 576, pose[:9].reshape(3,3),
                                pose[9:12], pose[12:])
        v.check(sha256(rgb.tobytes()).hexdigest()==expected, "Selected pixels changed")
        gold = frames[i]/255
        energy = ((rgb/255-gold)**2).mean(-1)
        cells += energy.reshape(9,64,16,64).sum((1,3))
        for key, mask in masks(gold@LUMA, rgb@LUMA/255, energy, xyz[tracks[i]], pose).items():
            counts[key] = counts.get(key, 0) + int(mask.sum())
            sums[key] = sums.get(key, 0.) + float(energy[mask].sum())
    v.check(counts["all"]==51*576*1024 and sums["all"]>0, "Sample count")
    stats = {k:[counts[k]/counts["all"], sums[k]/sums["all"],
                (sums[k]/max(counts[k],1))**.5] for k in sums}
    return dict(fraction_energy_rmse=stats, grid=(cells/cells.sum()).tolist())


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out.resolve()
    out.mkdir(mode=0o700)
    v.budget(out)
    folder = v.fit.DATA/"phase571-selected-20261214-223506"
    q = v.verified(folder/"report.json", SELECTED)
    sources = v.sources()
    v.check(q["status"]=="PASS" and q["evaluation"]==v.HELD.tolist() and
            q["pack"]==transfer.PACK_SHA and q["sources"]==sources and
            v.digest(Path(transfer.__file__))==TRANSFER, "P571 provenance")
    renderer = v.ablate.compile_checked(out)
    scenes = {info["scene"]:evaluate(info, folder, renderer) for info in q["scenes"]}
    v.check(set(scenes)=={"room","kitchen"} and sources==v.sources() and
            "mlx.core" not in sys.modules, "Execution drift")
    v.fit.write(out/"report.json", dict(status="PASS", selected=SELECTED, pack=q["pack"],
        scope="P571 training cameras only, overlapping masks, normalized RGB",
        fields=["pixel fraction","fraction of total squared error","RMSE"],
        views_per_scene=51, exact_renders=102, raw_reads=0, dev_reads=0, final_reads=0,
        source=v.digest(Path(__file__)), runtime=sources, transfer=TRANSFER,
        peak_rss=v.budget(out), scenes=scenes))


if __name__=="__main__":
    main()
