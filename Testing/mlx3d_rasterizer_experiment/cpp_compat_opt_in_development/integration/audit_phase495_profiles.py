"""CPU-only readback for the Phase 495 Room guard-position diagnostic."""
import argparse
from datetime import datetime
from fractions import Fraction
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import audit_phase494_profiles as warmup
from audit_phase492_profiles import HERE, digest, read, require

VERIFIER = "b2cf68969a23d50cb014bef120a05e304ce2603bb2c5774b72fe4bfa95f09f08"
ORDER = "ABBABAAB"
CHECKS = {
    "A": [0, 14, 28, 42, 54, 56, 69, 70, 84, 96, 98, 111],
    "B": [0, 14, 28, 40, 54, 56, 69, 70, 82, 96, 98, 111],
}


def association(rows, state):
    """Use integer nanoseconds until after checking the two directional thresholds."""
    require("".join(r["arm"] for r in rows) == ORDER, "Unexpected pairing or incomplete run")
    pairs, ratios = [], []
    for first in range(0, 8, 2):
        pair = rows[first:first+2]
        samples = {r["arm"]: r["cases"][state]["full"]["samples_ns"] for r in pair}
        require(all(len(series) == 12 and all(type(t) is int and t > 0 for t in series)
                    for series in samples.values()), "Invalid full-step sample series")
        a5, a6 = samples["A"][4:6]
        b5, b6 = samples["B"][4:6]
        ratio = Fraction(b5*a6, b6*a5)
        ratios.append(ratio)
        pairs.append(dict(pair=first//2+1, order=ORDER[first:first+2], ratio=float(ratio),
                          directional=ratio > 1, a5_ns=a5, a6_ns=a6, b5_ns=b5, b6_ns=b6,
                          a12_ns=samples["A"][11], b12_ns=samples["B"][11]))
    middle = median(ratios)
    return dict(pairs=pairs, median_ratio=float(middle), all_directional=min(ratios) > 1,
                median_gate=middle >= Fraction(11, 10),
                associated=min(ratios) > 1 and middle >= Fraction(11, 10))


def summarize(rows):
    result = {state: association(rows, state) for state in ("active", "ordinary")}
    arms = {arm: warmup.arm_summary(rows, arm) for arm in ("A", "B")}
    for arm, summary in arms.items():
        group = [r for r in rows if r["arm"] == arm]
        for name, stats in summary["states"].items():
            samples = [r["cases"][name]["full"]["samples_ns"] for r in group]
            stats["sample_five_ms"] = [s[4]/1e6 for s in samples]
            stats["sample_twelve_ms"] = [s[11]/1e6 for s in samples]
        leaders = [r["focus"] for r in group]
        summary["leaders"] = leaders
        summary["routing_agreement"] = len(set(leaders)) == 1 and "mixed-or-inconclusive" not in leaders
    return dict(association=result, arms=arms,
                both_states_associated=all(s["associated"] for s in result.values()),
                both_arms_stable=all(s["stable"] and s["active_symmetry_pass"] for s in arms.values()),
                common_leader=len({r["focus"] for r in rows}) == 1 and rows[0]["focus"] != "mixed-or-inconclusive")


NEW_FILES = ("run_phase495_placement.py", "phase291_320/phase495_observer.py",
             "test_phase495_observer.py", "phase291_320/PHASE493_RESULTS.md",
             "phase291_320/PHASE495_CONTRACT.md")
AUDIT_492 = "77bdf7563670a5f52d00b9bdd3e0dfbb6705ecba6c6e9be444b100d50aae6b73"


def preflight(arm, cpu, control, original_cpu):
    source = {key: digest(HERE / key) for key in NEW_FILES}
    expected = dict(control["manifest"]["jobs"][0], stage="495", workload="placement-profile",
                    arm=arm, warmup=16, phase492_sha256=AUDIT_492)
    require(cpu["phase"] == "495" and cpu["status"] == "PASS" and cpu["image_reads"] == 0
            and cpu["jobs"] == [expected]
            and cpu["source_sha256"] == {**original_cpu["source_sha256"], **source},
            "Invalid preflight or binding")
    scripts = {**control["manifest"]["scripts"], **source}
    require(all(digest(HERE / name) == pin for name, pin in scripts.items()), "Source drift")
    return dict(control["manifest"], phase="495", scripts=scripts, jobs=[expected])


def audit(cpu, paths):
    prior = warmup.prior
    require(digest(Path(prior.__file__)) == warmup.VERIFIER and digest(Path(warmup.__file__)) == VERIFIER,
            "Frozen readback libraries changed")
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
        with patch.multiple(warmup, WARMUPS={"A": 16, "B": 16}, CHECKS=CHECKS):
            row = warmup.profile(path, arm, manifests[arm], control["matrix"])
        require(previous < datetime.fromisoformat(row["lease"][0]["utc"]).timestamp(),
                "Stale preflight, overlapping workers or unexpected order")
        previous = datetime.fromisoformat(row["lease"][1]["utc"]).timestamp()
        rows.append(row)
    decision = summarize(rows)
    return dict(phase="495", audit="PASS", **decision,
                disposition="ASSOCIATED" if decision["both_states_associated"] else "INCONCLUSIVE",
                workers=rows, source_sha256=digest(Path(__file__)), verifier_sha256=VERIFIER,
                preflights={arm: digest(path) for arm, path in cpu.items()}, control_sha256=pin,
                scope="Room sample-position association only. No causal inference, speed claim or promotion.")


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
