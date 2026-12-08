"""Verify local phase receipts and emit a public summary without private paths."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def verify(path):
    evidence = json.loads(path.read_text())
    artifact_dir = path.with_name(path.stem + "_artifacts")
    manifest = json.loads((artifact_dir / "manifest.json").read_text())
    if manifest != evidence["manifest"]:
        raise ValueError("Manifest differs from report")
    if evidence["status"] != "PASS" or len(manifest["jobs"]) != len(evidence["workers"]):
        raise ValueError("Report is incomplete")
    expected_jobs = {json.dumps(job,sort_keys=True) for job in manifest["jobs"]}
    workers = []
    for worker in evidence["workers"]:
        name, result = worker["name"], worker["result"]
        if Path(name).name != name or not name:
            raise ValueError("Invalid worker name")
        job_key = json.dumps(result["job"],sort_keys=True)
        if job_key not in expected_jobs:
            raise ValueError("Duplicate or unexpected worker")
        expected_jobs.remove(job_key)
        checkpoint = worker["checkpoint"]
        confirmations = checkpoint["gate"]["confirmations"]
        if (len(confirmations) != 2 or checkpoint["free_memory_pct"] < 20
                or checkpoint["returncode"] or result["status"] != "PASS"
                or any(not 0 <= row["utilization_pct"] <= 35 or row["status"] != "PASS"
                       for row in confirmations)):
            raise ValueError("Invalid resource admission")
        delay = datetime.fromisoformat(confirmations[1]["utc"]) - datetime.fromisoformat(confirmations[0]["utc"])
        if delay.total_seconds() < 2:
            raise ValueError("Consecutive samples are too close")
        if (result["invariants"] != manifest["invariants"]
                or result["dependency_inventory_sha"] != evidence["runtime_dependency_sha256"]):
            raise ValueError("Source or dependency identity differs")
        for suffix, key in ((".json","report_sha"),(".log","log_sha")):
            if digest(artifact_dir / (name+suffix)) != checkpoint[key]:
                raise ValueError(f"Worker file changed: {name}{suffix}")
        if json.loads((artifact_dir / (name+".json")).read_text()) != result:
            raise ValueError("Aggregate worker data differ")
        workers.append(dict(job=result["job"],admission=confirmations,free_memory_pct=checkpoint["free_memory_pct"],
            report_sha=checkpoint["report_sha"],log_sha=checkpoint["log_sha"],checksums=result["output_checksums"],
            reused="reused_from" in worker))
    if expected_jobs:
        raise ValueError("Missing workers")
    return dict(phase=evidence["phase"],raw_report_sha=digest(path),
                runtime_dependency_sha256=evidence["runtime_dependency_sha256"],scripts=manifest["scripts"],
                invariants=manifest["invariants"],workers=workers,matrix=evidence["matrix"],
                executed=evidence["executed_verified"],reused=evidence["reused"],
                max_admitted_gpu_pct=evidence["peak_admitted_pct"],
                min_admitted_free_memory_pct=min(row["free_memory_pct"] for row in workers))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    summary = verify(args.input)
    with args.output.open("x") as stream:
        json.dump(summary,stream,indent=2)
        stream.write("\n")
    print(summary["phase"],summary["executed"],summary["max_admitted_gpu_pct"],summary["min_admitted_free_memory_pct"])


if __name__ == "__main__":
    main()
