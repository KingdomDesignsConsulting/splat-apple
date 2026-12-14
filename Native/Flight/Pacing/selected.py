"""Pacing probe for a separate selected scalar build. Only --pace records samples.
CLI: selected.py build|recover|pace|test followed by normal component options.
"""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import build
from clip import sub, digest, require

base_sources = build.sources


def sources(pin,counts):
    require(digest(HERE/"build.py")=="ea4701c1f2997c1b6fff48db0f6083fe02140e27020abd33d7a4e7b506436739",
            "Base builder identity")
    result = base_sources(pin,counts)
    text = result["Pacing.swift"]
    text = sub(text,"    var next = 0","    var probe:Probe?\n    var next = 0")
    text = sub(text,"        var pose =", "        var h0:UInt64 = 0, h1:UInt64 = 0, h2:UInt64 = 0, h3:UInt64 = 0\n        var pose =")
    text = sub(text,"        var row = Row()", """        if probe == nil { probe = Probe(t) }
        guard let witness = probe else { exit(9) }
        witness.encode(t,command)
        var row = Row()""")
    text = sub(text,"            guard cb.status == .completed && cb.error == nil else { exit(5) }",
               """            guard cb.status == .completed && cb.error == nil else { exit(5) }
            let hash = witness.read()""")
    text = sub(text,"                self.rows[i].gpuStart = first","""                self.rows[i].h0 = hash[0]
                self.rows[i].h1 = hash[1]
                self.rows[i].h2 = hash[2]
                self.rows[i].h3 = hash[3]
                self.rows[i].gpuStart = first""")
    result["Pacing.swift"] = text
    result["Probe.swift"] = (HERE/"Probe.swift").read_text()
    return result


def motion(original, text, *args):
    import json
    summary = original(text,*args)
    frames = json.loads(text.splitlines()[1])
    samples = []
    presented = []
    for f in frames:
        words = tuple(f["h"+str(i)] for i in range(4))
        require(all(type(n) is int and 0 <= n < 2**64 for n in words) and any(words),"Missing digest")
        samples.append(words)
        if f["presented"] > 0:
            presented.append(words)
    def counts(data):
        return dict(frames=len(data), unique=len(set(data)), changed=sum(a!=b for a,b in zip(data,data[1:])),
                    sha256=sha256(b"".join(n.to_bytes(8,"little") for row in data for n in row)).hexdigest())
    summary.update(grid=[80,45],completed_motion=counts(samples),presented_motion=counts(presented))
    require(len(set(presented)) > 1, "No presented motion")
    return summary


def main():
    import runpy
    mode = sys.argv.pop(1)
    with patch.object(build,"sources",sources):
        if mode == "build":
            import argparse
            import os
            os.umask(0o077)
            p = argparse.ArgumentParser()
            for name in ("report","preparation","out"):
                p.add_argument("--"+name,type=Path,required=True)
            p.add_argument("--report-sha256",required=True)
            a = p.parse_args()
            require(a.report_sha256 != build.CONTROL,"Use the selected training receipt")
            build.build(a.report.resolve(strict=True),a.report_sha256,a.out.absolute(),
                        dict(room=0,kitchen=0),a.preparation)
        elif mode == "recover":
            runpy.run_path(str(HERE/"relocate.py"),run_name="__main__")
        elif mode in ("pace","test"):
            import supervise
            base = supervise.telemetry
            inv = supervise.inventory
            def checked(args):
                proof = inv(args)
                proof.update(selector=digest(HERE/"selected.py"),probe=digest(HERE/"Probe.swift"))
                return proof
            with patch.object(supervise,"telemetry",lambda *a:motion(base,*a)), \
                    patch.object(supervise,"inventory",checked):
                if mode=="pace":
                    supervise.main()
                else:
                    runpy.run_path(str(HERE/"test_pacing.py"),run_name="__main__")
        else:
            raise ValueError("Unknown mode")


if __name__=="__main__":
    main()
