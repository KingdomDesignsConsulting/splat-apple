"""Deterministic CPU accounting tests, plus repeat identity checks for two native receipts."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from supervise import telemetry, check


def sample(scene="room", width=1280, rate=36):
    rows = []
    for i in range(600):
        now = 10+i/rate
        rows.append(dict(slot=i,anchor=([138,168] if scene=="room" else [90,49])[i//300],
                         width=width,height=width*9//16,visible=5000,area=48000000,scale=.8,
                         allocated=1000000,peakRSS=2000000,pose=[i]+[1]*15,began=now,
                         drawable=now+.001,encoded=now+.003,submitted=now+.004,gpuStart=now+.005,
                         gpuEnd=now+.007,completed=now+.008,presented=now+.014,callback=now+.015,
                         projectionMS=1.0,sortMS=.25))
    return rows


def compute(rows, scene="room", width=1280):
    return telemetry(f"PACE {scene} {width} 350000 321\n"+json.dumps(rows)+"\nPASS pace\n",
                     scene,width,321,350000)


class TestAccounting(unittest.TestCase):
    def test_zero_slots(self):
        rows = sample()
        rows[0]["presented"] = 0
        d = compute(rows)
        self.assertEqual(d["dropped"],[0])
        self.assertEqual(d["whole"]["shown"],599)
        self.assertAlmostEqual(d["whole"]["fps"],599/(599/36+.015))
        self.assertTrue(d["meets30"])

    def test_window(self):
        rows = sample()
        for row in rows[:30]:
            row["presented"] = 0
        d = compute(rows)
        self.assertGreater(d["whole"]["fps"],30)
        self.assertFalse(d["meets30"])
        self.assertTrue(d["meets15"])

    def test_fallback(self):
        result = compute(sample("kitchen",640,25),"kitchen",640)
        self.assertFalse(result["meets30"])
        self.assertTrue(result["meets15"])

    def test_reject_modified_rows(self):
        original = sample()
        for key, value in (("visible",350001),("area",48000001),("scale",0),("presented",float("nan")),
                           ("allocated",(13<<30)+1),("peakRSS",(13<<30)+1),("anchor",168),
                           ("slot",2),("height",360),("pose",original[1]["pose"]),
                           ("completed",0),("sortMS",50),("gpuStart",0),("presented",original[1]["presented"])):
            with self.subTest(key=key):
                rows = deepcopy(original)
                rows[0][key] = value
                with self.assertRaises(ValueError):
                    compute(rows)

    def test_empty_or_partial(self):
        rows = sample()
        for row in rows:
            row["presented"] = 0
        for trial in (rows, rows[:-1]):
            with self.assertRaises(ValueError):
                compute(trial)


def authenticated(path,pin):
    blob = path.read_bytes()
    check(sha256(blob).hexdigest()==pin, "Receipt identity")
    return blob


def repeat(pairs):
    proof, summaries, pids = None, [], set()
    for trial,(path,pin) in enumerate(pairs,1):
        p = Path(path)
        record = json.loads(authenticated(p,pin))
        inv = record["inventory"]
        job = inv["job"]
        check(record["status"]=="PASS" and record["cpu"] is False and record["exit_code"]==0
              and record["executed"]==1 and record["lock_events"][-1]["event"]=="owner_closed"
              and job.pop("trial")==trial and record["pid"] not in pids and record["samples"], "Not fresh")
        pids.add(record["pid"])
        check(proof is None or inv==proof,"Changed flight")
        proof = inv
        log = authenticated(p.parent/"display.log",record["stdout"]).decode()
        result = telemetry(log,job["scene"],job["width"],record["pid"],job["points"])
        check(record["display"]==result and (not summaries or
              summaries[0]["trajectory"]==result["trajectory"]), "Telemetry or camera drift")
        summaries.append(result)
    return dict(exact_path=True,scene=job["scene"],width=job["width"],runs=summaries,
                meets30=all(s["meets30"] for s in summaries),records=[p[1] for p in pairs])


if __name__ == "__main__":
    if len(sys.argv) == 1:
        unittest.main()
    else:
        cli = argparse.ArgumentParser()
        cli.add_argument("--trial",action="append",nargs=2,required=True)
        cli.add_argument("--out",type=Path,required=True)
        a = cli.parse_args()
        check(len(a.trial)==2,"Two independent samples required")
        result = repeat(a.trial)
        with a.out.open("x") as stream:
            json.dump(result,stream,sort_keys=True,indent=2)
        print(sha256(a.out.read_bytes()).hexdigest())
