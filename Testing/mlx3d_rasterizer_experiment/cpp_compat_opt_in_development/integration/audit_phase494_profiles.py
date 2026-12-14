"""Read the eight Phase 494 Room receipts without importing the training runtime."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import audit_phase492_profiles as prior
from audit_phase492_profiles import HERE, digest, host, memory, read, require


ORDER = "ABBABAAB"
WARMUPS = {"A": 2, "B": 16}
CHECKS = {"A": [0, 14, 28, 41, 42, 56, 70, 83],
          "B": [0, 14, 28, 42, 56, 69, 70, 84, 98, 111]}
VERIFIER = "b1920cd3f420f975621b5dabf9d7bf7a84be5df65c553e875628cffabb525343"


def measure(case, warmups, alloc):
    """Check the entire warmup sequence before reusing the frozen measured-sample estimator."""
    samples = case["full_step_samples"]
    require(len(samples) == warmups + 12, "Full update count")
    warm = samples[:warmups]
    for i, row in enumerate(warm, 1):
        require(row["sample"] == i and row["warmup"] is True and type(row["update_ns"]) is int
                and row["update_ns"] > 0, "Warmup sample order")
    for row in warm[2:]:
        alloc.extend(memory(row[k]) for k in ("allocator_before", "allocator_after"))
    # The frozen estimator expects two initial warmups and all twelve measured updates.
    data = prior.timing(dict(case, full_step_samples=warm[:2] + samples[warmups:]), alloc)
    full = data["full"]["samples_ns"]
    early, late = median(full[:3]), median(full[-3:])
    warm_ns = [s["update_ns"] for s in warm]
    fenced_ns = [s["update_ns"] for s in case["diagnostic_samples"][:2]]
    return dict(data, warmup_ns=warm_ns, warmup_total_ms=sum(warm_ns)/1e6,
                fenced_warmup_ns=fenced_ns, fenced_warmup_total_ms=sum(fenced_ns)/1e6,
                first_three_ms=early/1e6, last_three_ms=late/1e6,
                first_last_ratio=max(early, late)/min(early, late),
                sample_six_ms=full[5]/1e6, sample_six_over_neighbors=2*full[5]/(full[4]+full[6]))


def dispatch(matrix, arm):
    updates = 40 + WARMUPS[arm]
    require(matrix["kernel_factory_calls"] == updates and matrix["dispatch"] == dict(
        tile_calls=updates, filter_axes=["horizontal", "vertical"]*(updates+14), allocator_reads=2*updates),
        "Dispatch count or axis order")
    observed = matrix["host_samples"]
    require([row["allocator_read"] for row in observed] == CHECKS[arm] and
            all(row["legacy_workers"] == [] for row in observed), "Host check cadence")
    return [host(row) for row in observed]


def arm_summary(rows, arm):
    group = [r for r in rows if r["arm"] == arm]
    summary = prior.summarize(group, "room")
    for name, state in summary["states"].items():
        cases = [r["cases"][name] for r in group]
        state.update(worker_p90_ms=[c["full"]["p90_ms"] for c in cases],
                     sample_six_ms=[c["sample_six_ms"] for c in cases],
                     warmup_total_ms=[c["warmup_total_ms"] for c in cases],
                     first_last_ratios=[c["first_last_ratio"] for c in cases])
    ratios = summary["states"]["active"]["first_last_ratios"]
    return dict(summary, active_symmetry_pass=max(ratios) <= 1.10,
                qualifies=summary["target"] != "INCONCLUSIVE" and max(ratios) <= 1.10)


NEW_FILES = ("run_phase494_warmup.py", "phase291_320/phase494_observer.py",
             "test_phase494_observer.py", "phase291_320/PHASE493_RESULTS.md",
             "phase291_320/PHASE494_CONTRACT.md")
AUDIT_492 = "77bdf7563670a5f52d00b9bdd3e0dfbb6705ecba6c6e9be444b100d50aae6b73"


def preflight(arm, cpu, control, original_cpu):
    source = {key: digest(HERE / key) for key in NEW_FILES}
    expected = dict(control["manifest"]["jobs"][0], stage="494", workload="warmup-profile",
                    arm=arm, warmup=WARMUPS[arm], phase492_sha256=AUDIT_492)
    require(cpu["phase"] == "494" and cpu["status"] == "PASS" and cpu["image_reads"] == 0
            and cpu["jobs"] == [expected]
            and cpu["source_sha256"] == {**original_cpu["source_sha256"], **source},
            "Invalid preflight or binding")
    scripts = {**control["manifest"]["scripts"], **source}
    require(all(digest(HERE / name) == pin for name, pin in scripts.items()), "Source drift")
    return dict(control["manifest"], phase="494", scripts=scripts, jobs=[expected])


def profile(path, arm, manifest, old):
    report, folder, gates = prior.supervisor(path, manifest, 1)
    result = report["workers"][0]["result"]
    m = report["matrix"]
    calculated = sha256(json.dumps(m, sort_keys=True, allow_nan=False).encode()).hexdigest()
    require(m == result["result"] and result["output_checksums"] == {"result": calculated}
            and m["scene"] == "room" and m["warmups"] == WARMUPS[arm] and m["exact_gate"]
            and report["cooldown_events"] == sum(a["status"] == "BUSY" for a in report["gpu_gate_attempts"][0]),
            "Worker result or admission mismatch")
    for key in ("phase383_report_sha256", "full_step_samples_per_case", "diagnostic_samples_per_case",
                "prepared_target_reads", "raw_reads", "dev_reads", "final_reads", "compact_loss_sha256",
                "phase387_report_sha256", "tile_source_sha256", "header_sha256", "candidate_source_sha256"):
        require(m[key] == old[key], f"Unexpected profile scope: {key}")
    free = dispatch(m, arm) + [gates[0]["host_free"]]
    alloc = []

    def resources(rows):
        require(len(rows) == 2, "Resource boundary missing")
        for sample in rows:
            free.append(host(sample))
            alloc.append(memory(sample["allocator"]))

    resources(m["worker_resources"])
    cases = {}
    for case, ref in zip(m["cases"], old["cases"], strict=True):
        name = case["case"]
        require(all(case[k] == ref[k] for k in ("case", "camera", "initial_step", "output_signatures",
                    "checkpoint_sha256", "phase383_baseline_median_ms"))
                and case["exact_phase383"] and case["detached_loss_cotangent_exact"]
                and len(case["output_signatures"]["tensors"]) == 19
                and len(case["output_signatures"]["fields"]) == 7, "Reference or output mismatch")
        for mode in ("full", "instrumented"):
            model = folder / f"profile-room.private/{name}-{mode}.splat"
            require(not model.is_symlink() and digest(model) == ref["checkpoint_sha256"], "Model changed")
        resources(case["resources"])
        cases[name] = measure(case, WARMUPS[arm] if name == "active" else 2, alloc)
    require(list(cases) == ["active", "ordinary"] and len(alloc) == m["dispatch"]["allocator_reads"] + 6,
            "State or allocator coverage")
    ranks = [row["rank"] for row in cases.values()]
    lead = ranks[0]["comparison_leader"]
    focus = lead if all(r["routing_eligible"] and r["comparison_leader"] == lead for r in ranks) else "mixed-or-inconclusive"
    require(ranks == m["rankings"] and focus == m["next_focus"], "Recomputed routing differs")
    return dict(scene="room", arm=arm, name=path.name, sha256=digest(path), admission=gates[0],
                lease=report["lock_events"], minimum_free_pct=min(free), peak_active_cache_bytes=max(alloc),
                focus=focus, cases=cases)


def audit(cpu, paths):
    require(digest(Path(prior.__file__)) == VERIFIER, "Frozen readback library changed")
    name, pin, _ = prior.CONTROLS["room"]
    root = cpu["A"].parent.resolve()
    control = read(root / name, pin)
    historical_cpu = read(root / "phase418-room-cpu-20261214-090803.json", prior.CONTROLS["room"][2])
    history = read(root / "phase492-audit-20261214-191144.json", AUDIT_492)
    require(history["audit"] == "PASS" and history["scenes"]["room"]["target"] == "INCONCLUSIVE",
            "Historical Room evidence")
    manifests = {arm: preflight(arm, read(path), control, historical_cpu) for arm, path in cpu.items()}
    require(cpu["B"].parent.resolve() == root and manifests["A"]["scripts"] == manifests["B"]["scripts"],
            "CPU source mismatch")
    rows = []
    previous = max(path.stat().st_mtime for path in cpu.values())
    for arm, path in zip(ORDER, paths, strict=True):
        require(path.parent.resolve() == root, "Wrong evidence directory")
        row = profile(path, arm, manifests[arm], control["matrix"])
        require(previous < datetime.fromisoformat(row["lease"][0]["utc"]).timestamp(),
                "Stale preflight, overlapping workers or unexpected order")
        previous = datetime.fromisoformat(row["lease"][1]["utc"]).timestamp()
        rows.append(row)
    arms = {arm: arm_summary(rows, arm) for arm in WARMUPS}
    return dict(phase="494", audit="PASS", disposition="PASS" if arms["B"]["qualifies"] else "INCONCLUSIVE",
                arms=arms, workers=rows, source_sha256=digest(Path(__file__)), verifier_sha256=VERIFIER,
                preflights={arm: digest(path) for arm, path in cpu.items()}, control_sha256=pin,
                scope="Room measurement stability only. No speed comparison or promotion.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-cpu", type=Path, required=True)
    parser.add_argument("--b-cpu", type=Path, required=True)
    parser.add_argument("--reports", type=Path, nargs=8, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit({"A": args.a_cpu, "B": args.b_cpu}, args.reports)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print(report["disposition"], digest(args.out))


if __name__ == "__main__":
    main()
