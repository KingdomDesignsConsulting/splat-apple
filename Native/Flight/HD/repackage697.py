"""Build a separate candidate from RC5, with exact CPU and incumbent identity checks."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import living666 as previous

qa, tour, g = previous.qa, previous.tour, previous.g
check, digest = previous.check, previous.digest
PARENT = "b8c6c4e2ac2fce532615d073bb554c5d61eb16158806855ed2d8891119c05a86"
SOURCE = "e4a412e1d271033edf6def7396f01b03be78d7c7bc5615920978eddcc1d6332a"
FIT = "cb893af5587f577577b38878c4f4fa85660b57279e49eef18a56a9732f56f207"
SELECTION = "912a71b36da2875bb601c83de4221f88f71f8f7d69e446ca96b039a139bb8a5a"
CONFIRMATION = "866c21930980d2e2ea6f952d520da9f4a3c8224f4c227c999dc7e1a149b46e6c"
MODEL = "66b0b68d640c91ef5506edd2f97b655692db83ca7ab996691ea24e0adaac49c8"
PLY = "40c5982194e51c5ee0e373e3a521626ac444fbcd8dbc52a05b4b5b56c3a1db64"
APPEARANCE_SOURCE = "aebf01731ebd1a1dbad8779c89b39aa1df0f19f67aae25c524ccbb4646ee50e7"


def read(path, pin):
    check(digest(path) == pin, "Unreviewed receipt")
    report = json.loads(path.read_bytes())
    check(report["status"] == "PASS", "Incomplete receipt")
    return report


def qualification(a):
    check(a.selection_pin == SELECTION and a.confirmation_pin == CONFIRMATION,
          "Exact reviewed appearance receipts")
    selection = read(a.selection / "report.json", a.selection_pin)
    confirm = read(a.confirmation / "report.json", a.confirmation_pin)
    check(selection["phase"] == 689 and confirm["phase"] == 690 and
          selection["base"] == confirm["base"] == FIT and selection["roundtrip"] and
          selection["source"] == confirm["source"] == APPEARANCE_SOURCE and
          selection["chosen"] == 687 and selection["model"] == MODEL and selection["ply"] == PLY and
          selection["model"] == confirm["candidate"] and selection["chosen"] == confirm["chosen"] and
          selection["partition"] == confirm["partition"] and not selection["flythrough_reads"] and
          not confirm["flythrough_reads"] and confirm["confirmation_reads"] == 8 and
          not selection["gpu"] and not confirm["gpu"], "Appearance gate inputs")
    check(digest(a.selection / "living-room.bin") == selection["model"] and
          (a.selection / "living-room.bin").stat().st_size == 147442 * 64 and
          digest(a.selection / "living-room.ply") == PLY, "Candidate model bytes")
    old, new = confirm["baseline"], confirm["candidate_scores"]
    gate = (selection["chosen"] != 665 and new["psnr"] >= old["psnr"] + .05 and
            new["ssim"] >= old["ssim"] - .005 and new["coverage_half"] >= old["coverage_half"] - .01)
    check(gate and confirm["promotion_gate"], "Appearance gate failed")
    return gate, selection


def build(a):
    parent = read(a.parent / "receipt.json", PARENT)
    a.out.mkdir(mode=0o700)
    out = a.out.resolve()
    src, assets, app = (out / k for k in ("src", "inputs", "Build"))
    src.mkdir(); assets.mkdir()
    gate, selection = qualification(a)
    sources = {p.name: digest(p) for p in (a.parent / "src").iterdir()}
    check(sources == parent["sources"] and sources["Engine.swift"] == previous.ENGINE,
          "RC5 source drift")
    for name in sources:
        shutil.copyfile(a.parent / "src" / name, src / name)
    if gate:
        build_script = src / "build.sh"
        build_script.write_text(previous.sub(build_script.read_text(), "<string>666</string>", "<string>700</string>"))
    hashes = dict(previous.LIBRARY)
    if gate:
        hashes["living-room.bin"] = selection["model"]
    for name, pin in hashes.items():
        path = a.selection / name if gate and name == "living-room.bin" else a.parent / "Build/Library" / name
        check(digest(path) == pin, "Asset identity " + name)
        shutil.copyfile(path, assets / name)
    (out / "Pins.swift").write_bytes(qa.pin_source(hashes))
    with (out / "build.log").open("xb") as log:
        subprocess.run(["bash", src / "build.sh", assets, app, out / "Pins.swift"], timeout=120,
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    prior_mutation = qa.mutate
    def mutate(folder,case):
        if case in ("living-room.bin", "living-room.json"):
            (folder/case).write_bytes(b"bad")
        else:
            prior_mutation(folder,case)
    cpu_args = argparse.Namespace(build=app, benchmark_only=False, report_sha256=CONFIRMATION)
    with patch.object(qa,"mutate",mutate), patch.object(
            qa,"NEGATIVES",qa.NEGATIVES+("living-room.bin","living-room.json")):
        evidence = qa.exercise(cpu_args, hashes)
    inv = evidence["inventory"]
    check(inv["version"] == "0.66" and inv["build"] == ("700" if gate else "666"), "Bundle version")
    changed = {name: digest(src / name) for name in sources if digest(src / name) != sources[name]}
    check(set(changed) == ({"build.sh"} if gate else set()), "Unexpected code mutation")
    expected = ["room 350000 255", "kitchen 350000 255", "living-room 147442 248", "PASS verify"]
    check(evidence["before"]["--verify"]["stdout"].splitlines() == expected and
          evidence["before"]["--navigation-test"]["stdout"].endswith("PASS navigation"),
          "All scene identity and navigation checks")
    result = dict(status="PASS", phase=697, generator=digest(Path(__file__)), parent=PARENT,
                  fit=FIT, selection=a.selection_pin, confirmation=a.confirmation_pin, gate=gate,
                  candidate=hashes["living-room.bin"], sources={name:digest(src/name) for name in sources},
                  changed_sources=changed, inventory=inv, library_hashes=hashes, binary=digest(app/g.BIN),
                  cpu_checks=evidence,
                  gpu=False, installed_writes=0)
    with (out / "receipt.json").open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2); f.write("\n")
    print(result["binary"], digest(out / "receipt.json"))


def guarded(mode):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--package-receipt", type=Path, required=True)
    parser.add_argument("--package-pin", required=True)
    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    proof = read(args.package_receipt, args.package_pin)
    check(proof["phase"] == 697 and proof["parent"] == PARENT and
          proof["generator"] == digest(Path(__file__)) and proof["gate"], "Require qualifying staged appearance")
    hashes = proof["library_hashes"]
    check(set(hashes) == set(previous.LIBRARY) and all(pin == previous.LIBRARY[name]
          for name,pin in hashes.items() if name != "living-room.bin"), "Incumbent scene asset drift")

    def inventory(a):
        data = previous.original(a)
        check(data["files"][g.BIN] == proof["binary"] and
              all(data["files"]["Library/"+k] == pin for k,pin in hashes.items()) and
              data["pins"] == sha256(qa.pin_source(hashes)).hexdigest(), "Reviewed candidate inventory")
        data.update(phase=697, model=proof["candidate"], parent=PARENT, scenes=previous.SCENES,
                    package=args.package_pin)
        return data

    with patch.dict(g.ANCHORS, {"living-room":[51,146]}), patch.object(g,"inventory",inventory), \
         patch.object(tour,"telemetry",previous.telemetry):
        if mode == "tour" and "--tour" in remaining:
            tour.main()
        elif mode == "bench" and "--bench" in remaining:
            g.main()
        else:
            raise ValueError("Expected tour or bench CLI")


if __name__ == "__main__":
    os.umask(0o077)
    check(digest(Path(previous.__file__)) == SOURCE and all(digest(previous.HERE/name) == pin
          for name,pin in previous.CONTROL.items()), "Exact prior qualification sources")
    mode = sys.argv.pop(1)
    if mode == "build":
        cli = argparse.ArgumentParser()
        for key in ("parent", "selection", "confirmation", "out"):
            cli.add_argument("--" + key, type=Path, required=True)
        for key in ("selection-pin", "confirmation-pin"):
            cli.add_argument("--" + key, required=True)
        build(cli.parse_args())
    else:
        guarded(mode)
