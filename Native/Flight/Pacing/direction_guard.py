"""Additional signed sidecar checks around the unchanged native guards.
Use --package DIR --package-pin SHA, then --job synthetic|pace|bench and normal job options.
For synthetic and bench use --build and --binary-sha256 as in guard.py.
For pace use --scene, --trial and --width as in supervise.py.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import variant
import supervise
from supervise import g, check

original = g.inventory


def main():
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--package",type=Path,required=True)
    p.add_argument("--package-pin",required=True)
    p.add_argument("--job",choices=("synthetic","bench","pace"),required=True)
    cfg, other = p.parse_known_args()
    pkg = cfg.package.resolve(strict=True)

    def enhanced(args):
        check(g.verified_file(pkg/"receipt.json")==cfg.package_pin,"Package")
        record = json.loads((pkg/"receipt.json").read_bytes())
        check(record["status"]=="PASS" and g.verified_file(pkg/"check.json")==record["checks"] and
              record["direction"]==variant.RECEIPTS and record["training"]==variant.build.CONTROL and
              g.verified_file(HERE/"variant.py")==record["generator"], "Training or source drift")
        check({k:sha256(text.encode()).hexdigest() for k,text in variant.sources().items()} ==
              record["sources"] == {p.name:g.verified_file(p) for p in (pkg/"src").iterdir()}, "Code drift")
        if cfg.job=="pace":
            base = (args.installed or pkg/"Build").resolve(strict=True)
            guard_args = argparse.Namespace(build=base,binary_sha256=record["binary"],
                                             synthetic=None,bench=(args.scene,str(args.width)))
        else:
            base = args.build.resolve(strict=True)
            check(args.binary_sha256 == record["binary"] and bool(args.synthetic)==(cfg.job=="synthetic"),
                  "Wrong variant entry")
            guard_args = args
        proof = original(guard_args)
        check({p.name:g.verified_file(p) for p in (base/"Library").iterdir()}==record["library"] and
              all(record["library"][k]==pin for k,pin in variant.SIDE.items()) and
              proof["pins"]==record["pins"] and g.verified_file(base/"Checks/sha256.txt")==record["inventory"],
              "Sidecar inventory")
        proof.update(direction=variant.SIDE,package=cfg.package_pin, swift_pacing=g.verified_file(HERE/"Pacing.swift"),
                     wrapper=g.verified_file(Path(__file__).resolve()))
        if cfg.job=="pace":
            proof.update(job=dict(mode="pace",scene=args.scene,width=args.width,height=args.width*9//16,
                                  slots=600,points=350000,trial=args.trial,target=30,submit_hz=36))
        return proof

    if cfg.job=="pace":
        with patch.object(sys,"argv",[sys.argv[0],"--package",str(pkg),"--package-pin",cfg.package_pin,*other]), \
                patch.object(supervise,"inventory",enhanced):
            supervise.main()
    else:
        with patch.object(sys,"argv",[sys.argv[0],*other]), patch.object(g,"inventory",enhanced):
            g.main()


if __name__=="__main__":
    main()
