"""Prepare only the authenticated Kitchen development targets for later scoring."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import preflight_phase392_kitchen_dev_quality as verified
from mlx_gs import preview_checkpoint as preview
from phase295_prepare_sh0 import pose, raster_intrinsics
from prepare_phase341_kitchen_streamed import frame_bytes
from qualification_common import digest

PROOF = verified.RESULTS/"phase392-kitchen-metadata-20261211-184520.json"
PROOF_SHA256 = "cfbafe8840af15cec5ddf669041e6e5bac768c7ca70b25b0b255f63045e013c5"
DEV_SOURCE_SHA256 = "63654fc0fe47e1bbae65dbc416edc79af4717863ac948372540d3a10d2d6364d"
NATIVE_SIZE = (1558, 1039)
FRAME_BYTES = verified.SIZE[0]*verified.SIZE[1]*3
DEV_IDS = tuple(f"dev-{index:04d}" for index in range(12))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def write(path, data):
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256(data).hexdigest()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def bind(phase331, localization, descriptor, prepared, proof_path, proof_sha):
    proof = verified.read(proof_path, proof_sha)
    check(proof_sha == PROOF_SHA256 and
          proof == verified.verify(phase331, localization, descriptor, prepared),
          "Kitchen camera preflight changed")
    localized = verified.read(localization, proof["localization_sha256"])
    sources = [row for _, row in sorted(localized["poses"].items())]
    inventory = [{key: row[key] for key in ("name", "sha256")} for row in sources]
    check(len(sources) == len(DEV_IDS) and
          all(row["role"] == "dev" and Path(row["name"]).name == row["name"] and
              row["image_size"] == list(NATIVE_SIZE) for row in sources) and
          sha256(canonical(inventory)).hexdigest() == DEV_SOURCE_SHA256,
          "Frozen development image identities differ")
    readback = verified.read(verified.DOC/"phase331_kitchen_preflight_readback.json", verified.P331)
    bundle = readback["verified_seed_bundles"][str(proof["seed"])]
    normalization = verified.read(phase331/"seed-20402/receipt.json", bundle["receipt_sha256"])
    center = np.asarray(normalization["center"], dtype=np.float64)
    radius = normalization["radius"]
    transforms, intrinsics = [], []
    for source in sources:
        rotation, translation = pose(source["qvec"], source["tvec"])
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = rotation
        w2c[:3, 3] = (rotation@center+translation)/radius
        transforms.append(w2c)
        intrinsics.append(raster_intrinsics(source["intrinsics"], source["image_size"], verified.SIZE))
    check(sha256(np.stack(transforms).tobytes()).hexdigest() == proof["normalized_dev_w2c_sha256"] and
          sha256(np.stack(intrinsics).tobytes()).hexdigest() == proof["normalized_dev_intrinsics_sha256"],
          "Kitchen development camera arrays differ from the CPU preflight")
    cameras = [dict(id=identifier, role="dev", size=list(verified.SIZE), w2c=w2c.tolist(), intrinsics=k.tolist())
               for identifier, w2c, k in zip(DEV_IDS, transforms, intrinsics, strict=True)]
    return proof, sources, cameras


def assemble(fixture, images, out):
    if os.path.lexists(out):
        raise FileExistsError(out)
    proof, sources, cameras = bind(*fixture)
    with TemporaryDirectory(prefix=".phase392-kitchen-", dir=out.parent) as scratch:
        stage = Path(scratch)/"companion"
        stage.mkdir(mode=0o700)
        dev = stage/"development"
        dev.mkdir(mode=0o700)
        views = []
        for source, camera in zip(sources, cameras, strict=True):
            # This is the exact source verification, RGB decode and Lanczos path used by Phase 341.
            pixels = frame_bytes(images, source)
            check(len(pixels) == FRAME_BYTES, "Unexpected Kitchen development target byte count")
            name = camera["id"]+".rgb"
            views.append(dict(**camera, file=name, target_sha256=write(dev/name, pixels),
                              source_sha256=source["sha256"]))
        provenance = {name: proof[name] for name in ("localization_sha256", "descriptor_sha256", "prepared_sha256",
                      "protocol_sha256", "normalized_dev_w2c_sha256", "normalized_dev_intrinsics_sha256")}
        manifest = dict(phase=392, version=1, scene="Kitchen", size=list(verified.SIZE), views=views,
                        ordered_dev_source_sha256=DEV_SOURCE_SHA256, preflight_receipt_sha256=PROOF_SHA256,
                        **provenance)
        manifest_sha = write(dev/"manifest.json", canonical(manifest))
        receipt = dict(phase=392, status="PASS", scene="Kitchen", size=list(verified.SIZE),
                       development_manifest_sha256=manifest_sha, preflight_receipt_sha256=PROOF_SHA256,
                       ordered_dev_source_sha256=DEV_SOURCE_SHA256, development_views=len(views),
                       development_image_reads=len(views), development_target_bytes=len(views)*FRAME_BYTES,
                       training_target_reads=0, final_image_reads=0, **provenance)
        receipt_sha = write(stage/"receipt.json", canonical(receipt))
        sync_dir(dev)
        sync_dir(stage)
        # Reserve the name exclusively, then atomically replace our empty reservation with the completed tree.
        out.mkdir(mode=0o700, exist_ok=False)
        try:
            os.rename(stage, out)
        except OSError:
            out.rmdir()
            raise
        sync_dir(out.parent)
    return dict(receipt, receipt_sha256=receipt_sha)


def inputs(folder, expected_receipt_sha256):
    """Authenticate the companion manifest without opening any RGB targets."""
    receipt = verified.read(folder/"receipt.json", expected_receipt_sha256)
    manifest = verified.read(folder/"development/manifest.json", receipt["development_manifest_sha256"])
    check(receipt["phase"] == manifest["phase"] == 392 and receipt["status"] == "PASS" and
          receipt["scene"] == manifest["scene"] == "Kitchen" and manifest["version"] == 1 and
          receipt["size"] == manifest["size"] == list(verified.SIZE) and
          receipt["preflight_receipt_sha256"] == manifest["preflight_receipt_sha256"] == PROOF_SHA256 and
          receipt["ordered_dev_source_sha256"] == manifest["ordered_dev_source_sha256"] == DEV_SOURCE_SHA256 and
          receipt["development_views"] == receipt["development_image_reads"] == len(manifest["views"]) == len(DEV_IDS) and
          receipt["development_target_bytes"] == len(DEV_IDS)*FRAME_BYTES and
          receipt["training_target_reads"] == receipt["final_image_reads"] == 0 and
          receipt["descriptor_sha256"] == verified.V4 and
          all(receipt[key] == manifest[key] for key in ("localization_sha256", "descriptor_sha256",
              "prepared_sha256", "protocol_sha256", "normalized_dev_w2c_sha256", "normalized_dev_intrinsics_sha256")),
          "Kitchen development companion receipt or scope differs")
    for identifier, row in zip(DEV_IDS, manifest["views"], strict=True):
        check(row["id"] == identifier and row["role"] == "dev" and row["size"] == list(verified.SIZE) and
              row["file"] == identifier+".rgb" and
              all(preview.SHA256.fullmatch(row[key]) for key in ("target_sha256", "source_sha256")),
              "Unexpected Kitchen development camera or target identity")
    return receipt, manifest


def read_target(folder, row):
    identifier = row["id"]
    check(identifier in DEV_IDS and row["role"] == "dev" and row["file"] == identifier+".rgb",
          "Only authenticated Kitchen development rows can open targets")
    payload = preview.read_verified(folder/"development"/row["file"], row["target_sha256"], FRAME_BYTES)
    check(len(payload) == FRAME_BYTES, "Incorrect Kitchen development target size")
    return np.frombuffer(payload, dtype=np.uint8).reshape(verified.SIZE[1], verified.SIZE[0], 3)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase331", type=Path, default=verified.RESULTS/"phase331-kitchen-inputs-20261209-131213")
    cli.add_argument("--localization", type=Path,
                     default=verified.RESULTS/"phase329-kitchen-20261209-210225/development_localization.json")
    cli.add_argument("--descriptor", type=Path,
                     default=verified.RESULTS/"phase376-directional-full-budget-fixture-20261209-180126/descriptor.json")
    cli.add_argument("--prepared", type=Path, default=verified.RESULTS/"phase341-streamed-kitchen-20261209-163521/prepared")
    cli.add_argument("--preflight-receipt", type=Path, default=PROOF)
    cli.add_argument("--preflight-sha256", default=PROOF_SHA256)
    cli.add_argument("--metadata-only", action="store_true")
    cli.add_argument("--images", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    fixture = args.phase331, args.localization, args.descriptor, args.prepared, args.preflight_receipt, args.preflight_sha256
    if args.metadata_only:
        check(args.images is None and args.out is None, "Metadata verification requires no image or output argument")
        proof, _, _ = bind(*fixture)
        result = dict(proof, preflight_receipt_sha256=PROOF_SHA256, ordered_dev_source_sha256=DEV_SOURCE_SHA256)
    else:
        if args.images is None or args.out is None:
            cli.error("--images and --out are required for assembly")
        result = assemble(fixture, args.images, args.out)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
