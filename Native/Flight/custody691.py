"""Audit immutable Living Room inputs and archived scores, without opening target images."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path


PINS = {
    "map": ("phase662-mapbridge-20261216-035216", "ebdb62308996d9784cce2e0ab497749a95109497b37734fb044236082992df14"),
    "fit": ("phase665-living-20261216-041506", "cb893af5587f577577b38878c4f4fa85660b57279e49eef18a56a9732f56f207"),
    "seal": ("phase658-evaluation-20261216-024417", "afa5339c36c6f56357a4d2f6ab9ea1f72b2e7b8b356a479e96b705c117193be7"),
    "poses": ("phase670-independent-localized-20261217-103848", "3c84bc0c171459465507bfe36593a305adbdf6c8c6dcda507d795d6f23a5d5d0"),
    "scores": ("phase670-score-20261217-104215", "7ddea2b5c4c5cb080329f11bfeaa1c128cf91964069bddcaa8b9c7715611cf05"),
    "latest": ("phase672-bridge-localize-20261217-115918", "cca5bcb9bcaaba1a146b9375a2472cd720f9a465978ed59543548d494bda7c3b"),
}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    check(path.is_file() and not path.is_symlink(), "Expected regular file")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def audited(path, pin):
    check(digest(path) == pin, "Artifact drift at " + path.name)
    return pin


def main(args):
    os.umask(0o077)
    receipts = {}
    hashes = {}
    for name, (folder, pin) in PINS.items():
        item = args.results / folder / "report.json"
        hashes[name] = audited(item, pin)
        receipts[name] = json.loads(item.read_bytes())
        check(receipts[name]["status"] == "PASS", "Archived receipt incomplete")
    mapping, fit, seal, poses, scores, latest = (receipts[k] for k in PINS)
    root = args.results / PINS["map"][0] / "originals"
    check({p.name for p in root.iterdir()} == set(mapping["trim_files"]), "Original map member inventory")
    maps = {name: audited(root / name, pin) for name, pin in mapping["trim_files"].items()}
    check(fit["map"] == [maps[name] for name in ("cameras.bin", "images.bin", "points3D.bin")], "Fit/map lineage")
    check(fit["flythrough_reads"] == mapping["test_reads"] == 0, "Training scope")
    fit_root = args.results / PINS["fit"][0]
    models = {name: audited(fit_root / name, fit[key]) for name, key in (
        ("living-room.bin", "output"), ("living-room.ply", "ply"), ("seed.bin", "seed"), ("cameras.json", "cameras"))}
    check(seal["eval_only"] and not seal["training_use"] and len(seal["photos"]) == 24, "Evaluation scope")
    check(poses["accepted"] == latest["accepted"] and len(poses["accepted"]) == 4, "Accepted pose drift")
    known = set(seal["photos"])
    for record in (poses, latest):
        check(record["evaluation"] == hashes["seal"] and record["map"] == hashes["map"] and not record["gpu"] and not record["training_use"], "Pose scope")
        all_rows = record["accepted"] + record["rejected"]
        check(len(all_rows) == len(known) and set(row["name"] for row in all_rows) == known, "Sample partition drift")
        check(all(all(row[k] == seal["photos"][row["name"]][k] for k in ("source_frame", "sha256")) for row in all_rows), "Sample fingerprint drift")
    check(scores["model"] == hashes["fit"] and scores["poses"] == hashes["poses"] and scores["tested"] == 4, "Score lineage")
    check(scores["training_updates"] == scores["raw_video_reads"] == 0, "Score scope")
    accepted = {r["source_frame"]: r["sha256"] for r in poses["accepted"]}
    check(accepted == {r["index"]: r["target"] for r in scores["scores"]}, "Paired score sample identities")
    score_root = args.results / PINS["scores"][0]
    pictures = {"flythrough-comparison.jpg": audited(score_root / "flythrough-comparison.jpg", scores["sheet"])}
    for row in scores["scores"]:
        check({arm["arm"] for arm in row["arms"]} == {"seed", "fit"}, "Required paired arms")
        for arm in row["arms"]:
            name = f"{row['index']:04d}-{arm['arm']}.jpg"
            pictures[name] = audited(score_root / name, arm["image"])
    rc5 = args.build / "0.66-rc5-preview" / "Library"
    installed = {name: audited(rc5 / name, models[source]) for name, source in (
        ("living-room.bin", "living-room.bin"), ("living-room.json", "cameras.json"))}
    report = dict(status="PASS", phase=691, source=digest(Path(__file__)), receipts=hashes,
                  original_map=maps, fit_artifacts=models, archived_scored_renders=pictures,
                  installed_living_assets=installed, accepted=4, rejected=20,
                  target_pixels_decoded=0, target_files_opened=0, gpu=False, training_use=False)
    args.out.mkdir(mode=0o700)
    output = args.out / "report.json"
    with output.open("x") as stream:
        json.dump(report, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(digest(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("results", "build", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
