"""Fail-closed typed matrix, frame and admission validation."""
from datetime import datetime
import re

FIELDS = ("kind","workload","density","block","mode","seed")

def identity(job):
    return tuple(job[field] for field in FIELDS)

def indexed(rows, expected):
    identities = [identity(job) for job in expected]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate manifest worker identity")
    found = {}
    for row in rows:
        result = row["result"]
        key = identity(result["job"])
        if key in found or key not in identities or result["status"] != "PASS":
            raise ValueError("Duplicate, unexpected or failed worker")
        checks = result["output_checksums"]
        if not checks or not all(isinstance(v,str) and re.fullmatch(r"[0-9a-f]{64}",v)
                                 for v in checks.values()):
            raise ValueError("Invalid frame checksum")
        if "frames" in result:
            labels = [r.get("label",r.get("tag")) for r in result["frames"]]
            if len(set(labels)) != len(labels) or set(labels) != set(checks):
                raise ValueError("Frame labels do not match checksum identities")
            if any(r["rgb"] != checks[label] for r,label in zip(result["frames"],labels)):
                raise ValueError("Frame and checksum reports disagree")
        found[key] = result
    if set(found) != set(identities):
        raise ValueError("Required workers are missing")
    return found

def verify_interval(confirmations):
    times = [datetime.fromisoformat(sample["utc"]) for sample in confirmations]
    if any(t.tzinfo is None for t in times) or (times[1]-times[0]).total_seconds() < 2:
        raise ValueError("GPU confirmations must have valid timestamps at least two seconds apart")

def parity(a,b, expected_labels):
    if (set(a) != set(expected_labels) or set(b) != set(expected_labels) or a != b):
        raise ValueError("RGB mismatch or unexpected frame labels")
