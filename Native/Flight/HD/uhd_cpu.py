"""Render the pinned footprint comparison at a native 3840 by 2160 raster using CPU."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import types

EXPECTED = "72ef7f853c4c2e1310474a528af341489bf9fa66aa72a1d50f62e38ea4fd4a8f"

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--group",choices=("first","second"),required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    os.umask(0o077)
    folder=Path(__file__).resolve().parents[1]
    src=folder/"scaling.py"
    data=src.read_bytes()
    if sha256(data).hexdigest()!=EXPECTED:
        raise ValueError("Unreviewed footprint comparator")
    text=data.decode()
    edits=(
        ("W,H = 1920,1080","W,H = 3840,2160"),
        ("w > 1920 || h <= 0 || h > 1080","w > 3840 || h <= 0 || h > 2160"),
        ("<128<<20","<256<<20"),
        ("source=digest(Path(__file__))","source=digest(Path(__file__)),evaluation_source=EXPECTED,render_size=[3840,2160]"),
    )
    for before,after in edits:
        if text.count(before)!=1:
            raise ValueError("Source transform did not bind")
        text=text.replace(before,after)
    sys.path.insert(0,str(folder))
    uhd=types.ModuleType("uhd_cpu_audit")
    uhd.__file__=__file__
    uhd.EXPECTED=EXPECTED
    exec(compile(text,str(src),"exec"),uhd.__dict__)
    args.native=False
    # Reuse the verified fixture, scene proofs and work limit in the frozen comparison.
    uhd.main(args)
    result=json.loads((args.out/"report.json").read_bytes())
    if result["status"]!="PASS" or result["render_size"]!=[3840,2160]:
        raise ValueError("4K result identity")

if __name__=="__main__":
    main()
