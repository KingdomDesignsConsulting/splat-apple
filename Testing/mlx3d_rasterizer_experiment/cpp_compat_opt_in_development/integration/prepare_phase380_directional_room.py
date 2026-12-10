"""Reuse authenticated Room pixels and parameters for a fresh directional run."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from qualification_common import ROOT
sys.path.insert(0,str(ROOT))
from mlx_gs import prepared_train_streamed as stream
from mlx_gs.training import directional_identity, keyfix_identity, practical_checkpoint as codec

ORIGINAL = "phase358-portable-room-20261209-170635/packed"
SOURCE_REPORT = "phase358-room-reliability-20261209-171026.json"
SOURCE_SHA = "86c86ecf9dfcd3525ed1cb2e51a8258e39dc0d07b5f01fe59cb2b37fe4aceec9"
MODEL_PATH = "phase358-room-reliability-20261209-171026_artifacts/real_portable-room_4096x384x256_2_resumed.private/model.splat"
MODEL_SHA = "4880844e568b0db37c264179eb87a17d2728956fcc10406a6ae40f36977369d2"
ORIGINAL_DESCRIPTOR = "a6d0903b63a589e461f2010b4ab60e93fdd92a4c8610ac2e2c4d03f1502dba5d"
ORIGINAL_STORE = "3d04af37103db7f298f23bafa8c0928a069ffe964ff1e71a9d300680af3311b7"
NATIVE_REPORT = "phase375-integrated-directional-vjp-20261209-175232.json"
NATIVE_SHA = "13416e25fac0d4d7f263a83978a93c9312a8a341eb9d9ff02a9d47b7d0c106fa"
SEED = 38001
FIRST = 138
VIEWS = 251


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return (json.dumps(value,sort_keys=True,separators=(",",":"))+"\n").encode()


def write(path, data):
    with path.open("xb") as file:
        file.write(data)
    return digest(path)


def prepare(root, output):
    original = root / ORIGINAL
    model, report, native = (root / name for name in (MODEL_PATH,SOURCE_REPORT,NATIVE_REPORT))
    store = original/"prepared"
    manifest_path = store/"manifest.json"
    original_descriptor = original/"descriptor.json"
    require(all(digest(path)==sha for path,sha in (
        (model,MODEL_SHA),(report,SOURCE_SHA),(native,NATIVE_SHA),(manifest_path,ORIGINAL_STORE),
        (original_descriptor,ORIGINAL_DESCRIPTOR))),"Frozen Room stage/source differs")
    evidence, native_record = json.loads(report.read_bytes()), json.loads(native.read_bytes())
    require(evidence["status"]==native_record["status"]=="PASS" and
            evidence["matrix"]["exact_recovery"] and native_record["matrix"]["integrated_robustness_gate"] and
            native_record["manifest"]["jobs"][1]["workload"]=="room" and
            native_record["manifest"]["jobs"][1]["rows"]==[298,2209],"Required v4 signed or v3 training proof differs")
    header, state = codec.load(model,keyfix_identity.checkpoint_identity(ORIGINAL_DESCRIPTOR))
    require(header["steps"]==121 and header["population"]==4096 and len(state)==19,"Expected authenticated Room step121")
    spec = json.loads(original_descriptor.read_bytes())
    manifest = json.loads(manifest_path.read_bytes())
    geometry_path = store/"geometry.npz"
    require(spec["size"]==[384,256] and len(spec["views"])==VIEWS and
            spec["views"][FIRST]==dict(id="train-0138",role="train") and
            all(view["role"]=="train" for view in spec["views"]) and
            sorted(spec["sampler_order"])==list(range(VIEWS)) and digest(geometry_path)==manifest["geometry_sha256"],
            "Frozen Room source metadata differs")
    original_geometry = stream.read_geometry(geometry_path.read_bytes(),VIEWS)
    geometry = {**original_geometry,**{k:state["parameter_"+k] for k in codec.FIELDS}}
    order = [FIRST,*[slot for slot in spec["sampler_order"] if slot!=FIRST]]
    output.mkdir(exist_ok=False)
    prepared = output/"prepared"
    prepared.mkdir()
    with (prepared/"geometry.npz").open("xb") as dst:
        np.savez(dst,**geometry)
    protocol = dict(phase=380,experiment="fresh-directional-room-multirow",source_report_sha256=SOURCE_SHA,
                    integrated_v4_report_sha256=NATIVE_SHA,stage121_model_sha256=MODEL_SHA,
                    inherited_preparation_protocol_sha256=spec["protocol_sha256"],
                    inherited_prepared_sha256=ORIGINAL_STORE,source_descriptor_sha256=ORIGINAL_DESCRIPTOR,
                    geometry_sha256=digest(prepared/"geometry.npz"),train_views=VIEWS,seed=SEED,
                    first_slot=FIRST,source_sampler_relative_order_retained=True,optimizer_and_lineage="fresh")
    protocol_sha = write(output/"protocol.json",canonical(protocol))
    members = ["target-index.bin",*[f"targets-{shard:03d}.rgb" for shard in range((VIEWS+15)//16)]]
    for name in members:
        with (store/name).open("rb") as src,(prepared/name).open("xb") as dst:
            shutil.copyfileobj(src,dst)
    require(digest(prepared/"target-index.bin")==manifest["target_index_sha256"],"Stored target-index bytes differ")
    manifest_sha = write(prepared/"manifest.json",canonical(dict(manifest,geometry_sha256=protocol["geometry_sha256"])))
    descriptor = dict(spec,backend=directional_identity.BACKEND,version=4, seed=SEED,sampler_order=order,
                      protocol_sha256=protocol_sha,prepared_sha256=manifest_sha)
    descriptor_sha = write(output/"descriptor.json",canonical(descriptor))
    with stream.open_prepared(output/"descriptor.json",descriptor_sha,prepared) as (_, arrays):
        arrays["targets"].validate_all()
        require(all(arrays[key].tobytes()==geometry[key].tobytes() for key in geometry),"Fresh parameter bytes differ")
    require(digest(model)==MODEL_SHA and digest(original_descriptor)==ORIGINAL_DESCRIPTOR and
            digest(manifest_path)==ORIGINAL_STORE,"Authoring changed the frozen source")
    proof = dict(status="PASS",phase=380,descriptor_sha256=descriptor_sha,prepared_sha256=manifest_sha,
                 protocol_sha256=protocol_sha,target_index_sha256=manifest["target_index_sha256"],
                 target_validation="all_views",train_views=VIEWS,source_photo_reads=0,dev_reads=0,final_reads=0,
                 **{key:value for key,value in protocol.items() if key not in ("phase","train_views")})
    write(output/"receipt.json",canonical(proof))
    print(json.dumps(proof,sort_keys=True))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input-root",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    prepare(args.input_root.resolve(strict=True),args.out)
