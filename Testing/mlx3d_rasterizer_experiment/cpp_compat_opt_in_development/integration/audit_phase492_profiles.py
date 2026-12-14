"""Independent CPU readback of the frozen Phase 492 profile sequence. No MLX import."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from statistics import median, quantiles

HERE = Path(__file__).resolve().parent
CONTROLS = {
    "kitchen": ("phase417-kitchen-20261214-090904.json",
                "48be5366270cd297237300dc06a07c3ad0ad35a700f8a7dc7cc4cf9d6c856042",
                "f49003c24561ff9a8251ba2eddf33344db2b8f56f02e28dd497b606366cbcc12"),
    "room": ("phase418-room-20261214-091147.json",
             "e65db4eb9c221f433305f2e2f008f52d9434ba72c83e055b9bdc3817f0120bc8",
             "69e77b5a75b14b8e4b8140e41bc8013b46ad393d92be7fbbd908e872a5637641"),
}
ORDER = "kitchen room room kitchen room kitchen kitchen room".split()
ROUTES = ("projection_forward", "tile_plan", "raster_forward", "raster_backward",
          "loss_and_image_vjp", "adam_apply_fenced")
THERMAL = ("Note: No thermal warning level has been recorded\n"
           "Note: No performance warning level has been recorded\n"
           "Note: No CPU power status has been recorded")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path, pin=None):
    require(path.is_file() and not path.is_symlink(), f"Not an ordinary file: {path}")
    raw = path.read_bytes()
    require(pin is None or sha256(raw).hexdigest() == pin, f"Digest changed: {path}")
    return json.loads(raw)


def host(sample):
    free = sample.get("free_memory_pct", sample.get("free_pct"))
    require(20 <= free <= 100 and sample["thermal"] == THERMAL and not sample.get("legacy_workers"),
            "Host guard")
    return free


def memory(sample):
    active, cache = sample["active"], sample["cache"]
    require(0 <= active <= sample["peak"] and cache >= 0 and active + cache <= 13 * 2**30
            and sample["rss"] > 0, "Allocator guard")
    return active + cache


def admission(gate):
    attempts = gate["attempts"]
    require(gate["ceiling"] == 15 and 2 <= len(attempts) <= 12, "Admission bounds")
    times = []
    passed = False
    for i, a in enumerate(attempts, 1):
        stamp = datetime.fromisoformat(a["utc"])
        pct = a["utilization_pct"]
        ok = pct <= 15
        require(i == a["attempt"] and 0 <= pct <= 100 and a["status"] == ("PASS" if ok else "BUSY"),
                "Admission reading")
        if times:
            require((stamp - times[-1]).total_seconds() >= 2, "Admission separation")
            require(not (passed and ok) or i == len(attempts), "Earlier qualifying pair")
        times.append(stamp)
        passed = ok
    pair = [x["utilization_pct"] for x in attempts[-2:]]
    require(gate["confirmations"] == attempts[-2:] and max(pair) <= 15
            and gate["utilization_pct"] == pair[-1] and gate["host"]["legacy_workers"] == [],
            "Admission pair")
    return dict(pair=pair, peak=max(pair), host_free=host(gate["host"]), attempts=len(attempts),
                first=attempts[0]["utc"], last=attempts[-1]["utc"])


def supervisor(path, manifest, count):
    report = read(path)
    folder = path.with_name(path.stem + "_artifacts")
    require(folder.resolve(strict=True) == Path(report["artifacts"]) and not folder.is_symlink()
            and report["status"] == "PASS" and report["reused"] == 0
            and report["executed_verified"] == len(report["workers"]) == len(manifest["jobs"]) == count
            and report["manifest"] == manifest == read(folder / "manifest.json")
            and report["phase"] == manifest["phase"], "Supervisor or manifest")
    for name, pin in manifest["scripts"].items():
        require(digest(HERE / name) == pin, f"Source changed: {name}")
    start, end = report["lock_events"]
    require(start["event"] == "acquired" and end["event"] == "owner_closed" and start["pid"] == end["pid"]
            and start["path"] == end["path"] and start["path"].endswith("/gpu-experiment.lock"), "Lease")
    previous = datetime.fromisoformat(start["utc"])
    gates = []
    for job, w, attempts in zip(manifest["jobs"], report["workers"], report["gpu_gate_attempts"], strict=True):
        c, r = w["checkpoint"], w["result"]
        base = w["name"]
        require(base == Path(base).name and c == read(folder / (base + ".checkpoint.json"))
                and c["manifest"] == manifest and c["original"] == str(folder.resolve())
                and c["returncode"] == 0 and c["free_memory_pct"] >= 20 and r["status"] == "PASS"
                and c["job"] == r["job"] == job and job["gpu_ceiling"] == 15
                and r["invariants"] == manifest["invariants"] and c["gate"]["attempts"] == attempts
                and r == read(folder / (base + ".json"), c["report_sha"])
                and digest(folder / (base + ".log")) == c["log_sha"]
                and r["dependency_inventory_sha"] == report["runtime_dependency_sha256"] ==
                "c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa", "Worker identity")
        gate = admission(c["gate"])
        gates.append(gate)
        finish = datetime.fromisoformat(c["completed_utc"])
        require(previous < datetime.fromisoformat(gate["first"])
                and (finish - datetime.fromisoformat(gate["last"])).total_seconds() >= 4, "Worker chronology")
        previous = finish
    require(previous <= datetime.fromisoformat(end["utc"])
            and report["last_worker_exit"] == dict(name=report["workers"][-1]["name"], returncode=0)
            and report["peak_admitted_pct"] == max(g["peak"] for g in gates), "Closure")
    return report, folder, gates


def statistics(ns):
    require(all(type(t) is int and t > 0 for t in ns), "Invalid duration")
    return dict(samples_ns=ns, median_ms=median(ns)/1e6,
                p90_ms=quantiles(ns, n=10, method="inclusive")[-1]/1e6,
                min_ms=min(ns)/1e6, max_ms=max(ns)/1e6)


def timing(case, memory_samples):
    full, diagnostics = case["full_step_samples"], case["diagnostic_samples"]
    require(len(full) == 14 and len(diagnostics) == 7, "Sample counts")
    for group in (full, diagnostics):
        for i, sample in enumerate(group, 1):
            require(sample["sample"] == (i if i <= 2 else i-2) and sample["warmup"] is (i <= 2)
                    and sample["update_ns"] > 0, "Warmup or sample order")
            memory_samples.extend(memory(sample[k]) for k in ("allocator_before", "allocator_after"))
    stages = set(ROUTES) | {"loss_forward"}
    if case["case"] == "active":
        stages |= {"explicit_second_projection_vjp", "directional_pullback"}
    for row in diagnostics:
        calls = row["stage_calls_ns"]
        require(row["detached_loss_cotangent_exact"] and set(calls) == stages and all(
            len(ts) == (5 if name == "adam_apply_fenced" else 1)
            and all(type(t) is int and t > 0 for t in ts) for name, ts in calls.items()), "Fenced stage calls")
    full_stats = statistics([row["update_ns"] for row in full[2:]])
    stage_stats = {k: statistics([sum(r["stage_calls_ns"][k]) for r in diagnostics[2:]])
                   for k in sorted(stages)}
    require(full_stats == case["full_step"] and stage_stats == case["diagnostic_stages"], "Timing mismatch")
    loss = stage_stats["loss_and_image_vjp"]["median_ms"]
    raster = stage_stats["raster_backward"]["median_ms"]
    largest = max(ROUTES, key=lambda k: stage_stats[k]["median_ms"])
    leader = "loss_and_image_vjp" if loss > raster else "raster_backward" if raster > loss else "tie"
    top = stage_stats[largest]
    eligible = (leader == largest and top["median_ms"] >= 0.10 * full_stats["median_ms"]
                and top["p90_ms"] <= 1.30 * top["median_ms"])
    rank = dict(case=case["case"], view=case["camera"], largest_observable_stage=largest,
                loss_and_image_vjp_ms=loss, raster_backward_ms=raster, difference_ms=loss-raster,
                loss_to_raster_ratio=loss/raster, comparison_leader=leader, routing_eligible=eligible)
    return dict(full=full_stats, stages=stage_stats, rank=rank)


def profile(path, scene, control):
    report, folder, gates = supervisor(path, control["manifest"], 1)
    result = report["workers"][0]["result"]
    m, old = report["matrix"], control["matrix"]
    calculated = sha256(json.dumps(m, sort_keys=True, allow_nan=False).encode()).hexdigest()
    require(m == result["result"] and result["output_checksums"] == {"result": calculated}
            and m["scene"] == scene and m["exact_gate"] and m["kernel_factory_calls"] == 42
            and m["dispatch"] == dict(tile_calls=42, filter_axes=["horizontal", "vertical"]*56, allocator_reads=84),
            "Output or dispatch mismatch")
    mutable = {"cases", "rankings", "next_focus", "historical_context", "host_samples", "worker_resources"}
    require({k: v for k, v in m.items() if k not in mutable} ==
            {k: v for k, v in old.items() if k not in mutable}, "Unexpected profile scope")
    samples = m["host_samples"]
    require([s["allocator_read"] for s in samples] == [0, 14, 28, 41, 42, 56, 70, 83]
            and all(s["legacy_workers"] == [] for s in samples), "Periodic host coverage")
    free = [host(s) for s in samples] + [gates[0]["host_free"]]
    alloc = []
    def resources(rows):
        require(len(rows) == 2, "Resource boundary missing")
        for sample in rows:
            free.append(host(sample))
            alloc.append(memory(sample["allocator"]))
    resources(m["worker_resources"])
    cases = {}
    for case, prior in zip(m["cases"], old["cases"], strict=True):
        name = case["case"]
        require(all(case[k] == prior[k] for k in ("case", "camera", "initial_step", "output_signatures",
                    "checkpoint_sha256", "phase383_baseline_median_ms"))
                and case["exact_phase383"] and case["detached_loss_cotangent_exact"]
                and len(case["output_signatures"]["tensors"]) == 19
                and len(case["output_signatures"]["fields"]) == 7, "Reference or output mismatch")
        for mode in ("full", "instrumented"):
            model = folder / f"profile-{scene}.private/{name}-{mode}.splat"
            require(not model.is_symlink() and digest(model) == prior["checkpoint_sha256"], "Model changed")
        resources(case["resources"])
        cases[name] = timing(case, alloc)
    require(list(cases) == ["active", "ordinary"], "State coverage")
    ranks = [row["rank"] for row in cases.values()]
    lead = ranks[0]["comparison_leader"]
    focus = lead if all(r["routing_eligible"] and r["comparison_leader"] == lead for r in ranks) else "mixed-or-inconclusive"
    require(ranks == m["rankings"] and focus == m["next_focus"], "Recomputed routing differs")
    return dict(scene=scene, name=path.name, sha256=digest(path), admission=gates[0],
                lease=report["lock_events"], minimum_free_pct=min(free), peak_active_cache_bytes=max(alloc),
                focus=focus, cases=cases)


def summarize(rows, scene):
    group = [x for x in rows if x["scene"] == scene]
    require(len(group) == 4, "Need four fresh workers per scene")
    states = {}
    for name in ("active", "ordinary"):
        runs = [x["cases"][name] for x in group]
        medians = [x["full"]["median_ms"] for x in runs]
        spread = max(medians)/min(medians)
        pooled = statistics([t for x in runs for t in x["full"]["samples_ns"]])
        stages = {k: statistics([t for x in runs for t in x["stages"][k]["samples_ns"]])
                  for k in runs[0]["stages"]}
        states[name] = dict(worker_medians_ms=medians, spread=spread, stable=spread <= 1.10,
                            pooled=pooled, separately_fenced=stages)
    stable = all(s["stable"] for s in states.values())
    agreed = {x["focus"] for x in group}
    valid = stable and len(agreed) == 1 and "mixed-or-inconclusive" not in agreed
    return dict(states=states, stable=stable, target=group[0]["focus"] if valid else "INCONCLUSIVE")


def audit(cpu, paths):
    controls = {}
    for scene, path in cpu.items():
        name, pin, preflight = CONTROLS[scene]
        old = read(path.parent / name, pin)
        pre = read(path, preflight)
        require(path.stat().st_mtime_ns > (path.parent / name).stat().st_mtime_ns, "Stale preflight")
        require(pre["status"] == "PASS" and pre["image_reads"] == 0 and pre["jobs"] == old["manifest"]["jobs"]
                and pre["source_sha256"].items() <= old["manifest"]["scripts"].items(), "Preflight")
        controls[scene] = old
    rows = []
    for scene, path in zip(ORDER, paths, strict=True):
        require(path.parent.resolve() == cpu[scene].parent.resolve() and digest(path) != CONTROLS[scene][1]
                and path.stat().st_mtime_ns >= cpu[scene].stat().st_mtime_ns, "Historical or misplaced report")
        row = profile(path, scene, controls[scene])
        require(cpu[scene].stat().st_mtime <= datetime.fromisoformat(row["lease"][0]["utc"]).timestamp(),
                "CPU preflight after worker acquisition")
        last = (rows[-1]["lease"] if rows else controls[scene]["lock_events"])[-1]
        require(datetime.fromisoformat(last["utc"]) < datetime.fromisoformat(row["lease"][0]["utc"]),
                "Overlapping leases or unexpected order")
        rows.append(row)
    scenes = {s: summarize(rows, s) for s in CONTROLS}
    decision = "PASS" if all(v["target"] != "INCONCLUSIVE" for v in scenes.values()) else "INCONCLUSIVE"
    return dict(phase="492", audit="PASS", disposition=decision, scenes=scenes, workers=rows,
                source_sha256=digest(Path(__file__)), preflights={k: digest(v) for k, v in cpu.items()},
                scope="Order-balanced attribution only. Fenced measurements overlap. No speed comparison.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for scene in CONTROLS:
        parser.add_argument(f"--{scene}-cpu", type=Path, required=True)
    parser.add_argument("--reports", type=Path, nargs=8, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(dict(kitchen=args.kitchen_cpu, room=args.room_cpu), args.reports)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print(report["disposition"], digest(args.out))


if __name__ == "__main__":
    main()
