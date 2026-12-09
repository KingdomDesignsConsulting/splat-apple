"""Independently audit retained Phase 295 records on CPU, without importing MLX."""
import argparse
import hashlib
import json
import math
import struct
from datetime import datetime
from pathlib import Path
from statistics import fmean, median

import numpy as np

PROTOCOL = "5a88cedd1b7d51ac339947dc22073780c556c00daf5d5aac09315d91bcb5509d"
FIELDS = {"means": (3,), "scales": (3,), "quaternions": (4,), "opacities": (1,), "sh_coeffs": (1,3)}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def state_sha(arrays):
    h = hashlib.sha256()
    for tensor in arrays:
        a = np.ascontiguousarray(tensor)
        h.update(repr((a.shape,a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def checkpoint(path, result, seed):
    verify(sha(path) == result["checkpoint_sha256"], "checkpoint file checksum")
    with path.open("rb") as f:
        magic = f.read(8)
        length, = struct.unpack("<I",f.read(4))
        checksum = f.read(32)
        verify(magic==b"SPLATGS2" and 0<length<=16384, "checkpoint prefix")
        raw = f.read(length)
        verify(hashlib.sha256(raw).digest()==checksum, "checkpoint metadata checksum")
        h = json.loads(raw)
        n = h["population"]
        runtime = h["runtime"]
        verify(h["identity"]==result["identity"] and h["steps"]==600 and h["version"]==2
               and h["sh"]==0 and h["rates"]==[.00016,.005,.001,.05,.0025], "checkpoint identity")
        verify(128<=n<=6144 and n==result["steps"][-1]["population"]
               and runtime["seed"]==seed and runtime["sampler_order"]==list(range(255))
               and runtime["edits"]==5 and runtime["next_id"]==result["events"][-1]["next_id"], "checkpoint metadata")
        verify(runtime["policy"]==dict(interval=120,growth=128,min_points=128,max_points=6144,
                                       prune_opacity=.02,split_scale=.075), "checkpoint policy")
        layout = [(prefix+"_"+k,(n,*shape),"<f4") for prefix in ("parameter","m","v") for k,shape in FIELDS.items()]
        layout += [(k,(n,),dt) for k,dt in (("ids","<i8"),("parents","<i8"),("score","<f4"),("observations","<u4"))]
        values = {}
        verify(len(layout)==len(h["checksums"]), "checkpoint layout")
        for k,shape,dt in layout:
            payload = f.read(math.prod(shape)*np.dtype(dt).itemsize)
            verify(hashlib.sha256(payload).hexdigest()==h["checksums"][k], "tensor hash")
            arr = np.frombuffer(payload,dt).reshape(shape)
            verify(np.isfinite(arr).all(), "checkpoint finite state")
            if k.startswith("v_") or k=="score":
                verify((arr>=0).all(), "negative second moment/score")
            values[k] = arr
        verify(not f.read(1), "unexpected checkpoint length")
    ids,parents = values["ids"],values["parents"]
    verify((np.diff(ids)>0).all() and ids[0]>=0 and (parents>=-1).all()
           and (parents<ids).all() and ids[-1]<runtime["next_id"], "lineage")
    parameters = [values["parameter_"+k] for k in FIELDS]
    moments = [values[p+"_"+k] for k in FIELDS for p in ("m","v")]
    steps = [np.array(600,dtype="<u8")]*len(FIELDS)
    tail = [values[k] for k in ("ids","parents","score","observations")]
    verify(state_sha(parameters+moments+steps+tail)==result["step600_state_sha256"], "step 600 state digest")
    return n


def metrics(sample, dev_names):
    rows = sample["per_view"]
    verify([v["name"] for v in rows]==dev_names, "development sampler")
    pair = {key:fmean(v[key] for v in rows) for key in ("psnr","ssim")}
    for key,avg in pair.items():
        verify(math.isfinite(avg) and abs(avg-sample[key])<=1e-12, "metric average")
    ints = [v["interactions"] for v in rows]
    verify(all(isinstance(x,int) and 0 <= x <= 2_000_000 for x in ints), "interaction cap")
    return dict(**pair, max_interactions=max(ints))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--integration",type=Path,required=True)
    p.add_argument("--bundles-root",type=Path,help="Optional private folder containing p295-center-{seed} bundles")
    args = p.parse_args()
    root = args.integration
    evidence = args.report.with_name(args.report.stem+"_artifacts")
    report = read(args.report)
    manifest = read(evidence/"manifest.json")
    verify(report["manifest"]==manifest and report["phase"]=="295" and report["status"]=="PASS"
           and report["executed_verified"]==3 and report["reused"]==0, "campaign identity")
    protocol_file = root/"phase291_320/bonsai_protocol.json"
    verify(sha(protocol_file)==PROTOCOL, "protocol hash")
    protocol = read(protocol_file)
    roles = {role:sorted(v["name"] for v in protocol["views"] if v["role"]==role)
             for role in ("train","dev","final")}
    verify([len(v) for v in roles.values()]==[255,15,22] and len(set(sum(roles.values(),[])))==292, "split")
    for name,s in manifest["scripts"].items():
        verify(sha(root/name)==s, f"script identity: {name}")
    wheels = root/"phase291_320/wheels.json"
    verify(read(wheels)==read(evidence/"wheel_cache_manifest.json") and not read(wheels)["missing"], "wheel inventory")
    locks = report["lock_events"]
    verify([v["event"] for v in locks]==["acquired","owner_closed"] and locks[0]["pid"]==locks[1]["pid"]
           and Path(locks[0]["path"]).parts[-3:]==("Caches","SplatApple","gpu-experiment.lock")
           and locks[0]["path"]==locks[1]["path"], "lease lifecycle")
    dt = datetime.fromisoformat
    prev = dt(locks[0]["utc"])
    seeds = [20402,20403,20404]
    verify(len(manifest["jobs"])==len(report["matrix"])==len(report["workers"])==len(report["gpu_gate_attempts"])==3,
           "worker count")
    summaries = []
    for i,(worker,seed) in enumerate(zip(report["workers"],seeds)):
        job = manifest["jobs"][i]
        verify(job["seed"]==seed and job["protocol_sha256"]==PROTOCOL and job["steps"]==600 and job["mode"]=="dynamic-frozen"
               and job["gpu_ceiling"]==35 and job["block"]==i and job["workload"]=="bonsai", "unexpected job")
        stem = f"real_bonsai_4096x256x192_{i}_dynamic-frozen"
        verify(worker["name"]==stem, "unexpected worker name")
        get = lambda ext: evidence/(stem+ext)
        receipt = read(get(".checkpoint.json"))
        raw = read(get(".json"))
        r = raw["result"]
        verify(worker["checkpoint"]==receipt and worker["result"]==raw and raw["status"]=="PASS"
               and job==receipt["job"]==raw["job"] and receipt["returncode"]==0 and receipt["manifest"]==manifest,
               "receipt identity")
        verify(receipt["report_sha"]==sha(get(".json")) and receipt["log_sha"]==sha(get(".log"))
               and raw["dependency_inventory_sha"]==report["runtime_dependency_sha256"]
               and raw["invariants"]==manifest["invariants"], "receipt digests")
        verify(raw["output_checksums"]=={k:r[k] for k in ("checkpoint_sha256","step600_state_sha256","step601_state_sha256")},
               "state receipts")
        gate = receipt["gate"]
        confirmations = gate["confirmations"]
        verify(gate["ceiling"]==35 and confirmations==gate["attempts"][-2:]==report["gpu_gate_attempts"][i][-2:]
               and len(confirmations)==2 and all(c["status"]=="PASS" and 0<=c["utilization_pct"]<=35 for c in confirmations)
               and receipt["free_memory_pct"]>=20, "worker admission")
        first,last = (dt(c["utc"]) for c in confirmations)
        finished = dt(receipt["completed_utc"])
        verify(prev<=first and (last-first).total_seconds()>=2 and last<finished
               and (finished-last).total_seconds()>=r["setup_seconds"]+r["elapsed_seconds"]+4, "admission timing")
        prev = finished
        n = checkpoint(get(".private.splat"), r, seed)
        endpoint = read(get(".endpoint.json"))
        for key,value in endpoint.items():
            if key=="resource_samples":
                value_expected=r[key][:-1]
            else:
                value_expected=r[key]
            verify(value==value_expected,"endpoint sidecar "+key)
        if args.bundles_root:
            folder=args.bundles_root/f"p295-center-{seed}"
            b=read(folder/"receipt.json")
            verify(b["seed"]==seed and b["protocol_sha256"]==PROTOCOL and b["initial_state_sha256"]==sha(folder/"initial_state.npz")
                   and b["camera_order"]==roles["train"]+roles["dev"] and b["map_sha256"]==protocol["map_sha256"], "input bundle")
            with np.load(folder/"initial_state.npz",allow_pickle=False) as data:
                verify(state_sha([data["landmark_ids"],data["means"]])==r["cloud_sha256"],"selected cloud identity")
        history=r["steps"]
        verify(len(history)==600 and all(s["step"]==j+1 and s["view"]==roles["train"][j%255] and math.isfinite(s["loss"])
                   and s["ms"]>0 and 128<=s["population"]<=6144 for j,s in enumerate(history)), "physical sampler")
        verify([e["step"] for e in r["events"]]==list(range(120,601,120)), "edit schedule")
        for e in r["events"]:
            verify(e["after"]==e["before"]+e["cloned"]+e["split"]-e["pruned"] and e["cloned"]+e["split"]<=128
                   and e["after"]==history[e["step"]-1]["population"] and e["before"]==history[e["step"]-2]["population"],
                   "edit bounds")
        resources=r["resource_samples"]
        verify([v["stage"] for v in resources]==["start","targets_loaded",*range(60,601,60),"checkpoint","restored"],
               "resource schedule")
        memory=[s["memory"] for s in history]+[v["allocator"] for v in resources]
        thermal_ok=all("critical" not in v["thermal"].lower() and "severe" not in v["thermal"].lower() and v["thermal"].strip()
                       for v in resources)
        max_combined=max(m["active"]+m["cache"] for m in memory)
        verify(thermal_ok and min(v["free_pct"] for v in resources)>=20 and max_combined<=13*2**30
               and max(m["cache"] for m in memory)<=6*2**30,"sampled resources")
        initial=metrics(r["initial"],roles["dev"])
        curve=[dict(step=0,seconds=0.,**initial)]
        for j,v in enumerate(r["curve"],1):
            verify(v["step"]==j*60 and curve[-1]["seconds"]<v["model_ready_seconds"]<=v["observed_seconds"], "evaluation cadence")
            curve.append(dict(step=v["step"],seconds=v["observed_seconds"],**metrics(v["metrics"],roles["dev"])))
        verify(len(curve)==11 and curve[-1]["seconds"]<=r["elapsed_seconds"]
               and report["matrix"][i]=={"seed":seed,"final":r["curve"][-1]["metrics"]},"matrix")
        deltas=r["continuation_max_deltas"]
        verify(len(deltas)==24 and all(math.isfinite(v) and v>=0 for v in deltas) and not any(deltas[15:22])
               and deltas[-1]==0,"recorded continuation")
        crossings={}
        for key,target in (("psnr",14),("psnr",16),("ssim",.40)):
            crossings[f"{key}_{target}"]=next(({"step":v["step"],"observed_seconds":v["seconds"]} for v in curve if v[key]>=target),None)
        summaries.append(dict(seed=seed,admission=confirmations,admission_free_pct=receipt["free_memory_pct"],
                              setup_seconds=r["setup_seconds"],elapsed_seconds=r["elapsed_seconds"],curve=curve,
                              sampled_crossings=crossings,population=n,events=r["events"],max_continuation_delta=max(deltas),
                              max_interactions_sampled=max(s["max_interactions"] for s in curve),
                              min_free_pct=min(v["free_pct"] for v in resources),peak_mlx_bytes=max(m["peak"] for m in memory),
                              max_live_plus_cache_bytes=max_combined, peak_rss_bytes=max(m["rss"] for m in memory),
                              hashes=dict(checkpoint=r["checkpoint_sha256"],endpoint=sha(get(".endpoint.json")),
                                          worker=receipt["report_sha"],log=receipt["log_sha"],cloud=r["cloud_sha256"],
                                          step600=r["step600_state_sha256"],step601=r["step601_state_sha256"])))
    verify(prev<=dt(locks[-1]["utc"]), "lease premature release")
    print(json.dumps(dict(scope="CPU receipt, checkpoint, sampler and development aggregate audit. GPU restore/RGB/next-state checks are retained worker assertions.",
                          phase=295, fresh=3,resumed=0,failures_in_this_matrix=0,protocol_sha256=PROTOCOL,
                          actual_prepared_clouds_verified=bool(args.bundles_root),report_sha256=sha(args.report),
                          source_inventory=manifest["scripts"],wheel_inventory_sha256=sha(wheels),isolated_dependency_sha256=report["runtime_dependency_sha256"],
                          workers=summaries,median_endpoint_psnr=median(s["curve"][-1]["psnr"] for s in summaries),
                          median_endpoint_ssim=median(s["curve"][-1]["ssim"] for s in summaries)),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
