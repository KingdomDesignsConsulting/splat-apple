"""Phase 554 training-only image metrics for the frozen Flight baseline."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter

import reference

SEQUENCE = "phase501-sequence-native-20261214-201739"
SEQUENCE_SHA = "5c63751a95f9a7a4297a853e6a6ab3d68b363cedb2f6dfaec579c0b67c5deeff"


original_metrics = reference.metrics


def metrics(image, target):
    result = original_metrics(image, target)
    image = image.astype(float) / 255
    target = target.astype(float) / 255
    vectors = []
    for rgb in (image, target):
        y = rgb @ np.array([0.2126, 0.7152, 0.0722])
        vectors.append(np.stack([np.diff(y, axis=1)[:-1], np.diff(y, axis=0)[:, :-1]], axis=-1))
    candidate, truth = vectors
    target_rms = np.sqrt(np.mean(truth**2))
    estimated_rms = np.sqrt(np.mean(candidate**2))
    result["detail"] = dict(
        edge_error=float(np.sqrt(np.mean((candidate-truth)**2))),
        relative_edge_energy=float(estimated_rms / max(target_rms, 1e-9)),
        edge_alignment=float(np.mean(candidate*truth) / max(estimated_rms*target_rms, 1e-9)),
        bandpass_mae=[
            float(np.mean(np.abs(gaussian_filter(image-target, (s,s,0)) -
                                 gaussian_filter(image-target, (2*s,2*s,0)))))
            for s in (0.7, 1.4, 2.8)
        ],
    )
    return result


def verify(path, pin):
    return json.loads(reference.preview.read_verified(path, pin, 2 << 20))


def baseline():
    root = reference.RESULTS / SEQUENCE
    manifest = verify(root / "receipt.json", SEQUENCE_SHA)
    library = reference.RESULTS.parents[3] / "Build/0.5/Library"
    rows = []
    with patch.object(reference, "metrics", metrics):
        for scene, name, cameras in (
            ("room","03-room-640-1",(138,168)),
            ("kitchen","04-kitchen-640-1",(90,49)),
        ):
            record, = [r for r in manifest["attempts"] if r["name"] == name]
            receipt = verify(root / name / "receipt.json", record["sha256"])
            reference.check(receipt["status"] == "PASS" and
                            receipt["lock_events"][-1]["event"] == "owner_closed", "Missing closed lease")
            for case, camera in zip((0,2),cameras,strict=True):
                file = f"{camera}.bgra"
                rgb = reference.decode(root / name / "frames" / file, receipt["outputs"]["hashes"][file], (640,360))
                row = reference.score(scene,case,rgb,library)
                rows.append(dict(scene=scene, case=case, old=row["old"]["detail"], current=row["new"]["detail"]))
    return rows


def self_test():
    y,x = np.mgrid[:64,:64]
    pattern = np.repeat((80 + ((x//8 + y//8)%2)*96)[:,:,None],3,axis=2)
    same = metrics(pattern,pattern)["detail"]
    shifted = metrics(np.roll(pattern,3,axis=1),pattern)["detail"]
    blurred = metrics(gaussian_filter(pattern.astype(float),(1,1,0)),pattern)["detail"]
    reference.check(same["edge_error"] == 0 and abs(same["edge_alignment"]-1) < 1e-9 and
                    abs(shifted["relative_edge_energy"] - 1) < 0.05 and shifted["edge_alignment"] < same["edge_alignment"] and
                    blurred["relative_edge_energy"] < same["relative_edge_energy"],"Edge validation failed")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    self_test()
    rows = baseline()
    with args.out.open("x") as file:
        json.dump(dict(status="PASS", scope="matched training crops", sequence=SEQUENCE_SHA,
                       source=sha256(Path(__file__).read_bytes()).hexdigest(), rows=rows),
                  file, indent=2, allow_nan=False)
