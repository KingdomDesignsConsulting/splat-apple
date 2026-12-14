"""Phase 596–600 CPU-only package integrity, relocation and recovery.
Run against a reviewed package in fresh private scratch. Installation is separate.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import build
import check
from clip import digest, require


def tree(root):
    files = {}
    require(root.is_dir() and not root.is_symlink(), "Root")
    for p in sorted(root.rglob("*")):
        require(not p.is_symlink() and (p.is_file() or p.is_dir()), "Unexpected package entry")
        if p.is_file():
            files[str(p.relative_to(root))] = digest(p)
    return files


def verify(root, rec):
    files = tree(root)
    require(set(files) == {str(member) for member in check.MEMBERS} |
            {"Library/"+name for name in rec["library"]} | {"Checks/sha256.txt","Checks/Pins.swift"},
            "Unexpected package members")
    require(files[build.BIN] == rec["binary"] and files["Checks/sha256.txt"] == rec["inventory"] and
            files["Checks/Pins.swift"] == rec["pins"] and all(
            files["Library/"+name] == pin for name,pin in rec["library"].items()), "Packaging pins")
    inv = check.inventory(root,rec["library"])
    require((inv["version"],inv["build"]) == ("0.65","600"), "Package version")
    return files


def run(args):
    package = args.package.resolve(strict=True)
    require(digest(package/"receipt.json") == args.package_pin, "Reviewed package")
    record = json.loads((package/"receipt.json").read_bytes())
    require(record["status"] == "PASS" and digest(package/"check.json") == record["checks"] and
            digest(args.report) == record["training"], "Training provenance")
    if "direction" in record:
        import variant
        require(digest(HERE/"variant.py")==record["generator"] and record["direction"]==variant.RECEIPTS, "Variant")
        expected = variant.sources()
    else:
        require(digest(HERE/"build.py")==record["generator"], "Generator")
        expected = build.sources(record["training"],{k:record["raw_reads"][k] for k in ("room","kitchen")})
    require({name:sha256(s.encode()).hexdigest() for name,s in expected.items()} == record["sources"],
        "Regeneration failed")
    require(all(digest(package/"src"/name)==pin for name,pin in record["sources"].items()), "Source mutation")
    source = package/"Build"
    files = verify(source, record)
    if args.installed:
        require(verify(args.installed,record)==files,"Installed package differs")
        source = args.installed.resolve(strict=True)
    out = args.out.absolute()
    require(not out.is_relative_to(source) and not out.is_symlink() and not out.exists(),"Fresh scratch only")
    out.mkdir(mode=0o700)
    moved = out/"Flight Viewer – Offline"
    shutil.copytree(source,moved)
    require(verify(moved,record)==files,"Copied package differs")
    home = out/"Empty Home"
    home.mkdir()
    def invoke(option, expected):
        return subprocess.run([str(moved/check.EXE),option], env=dict(HOME=str(home),PATH="/usr/bin:/bin",LC_ALL="C"),
                              stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,cwd=home,timeout=60,
                              check=expected==0)
    def exercise():
        result = {}
        for mode in ("--verify","--navigation-test"):
            r = invoke(mode,0)
            require(r.stdout.strip().endswith("PASS "+("verify" if mode=="--verify" else "navigation")),mode)
            result[mode] = r.stdout.strip()
        return result
    first = exercise()
    # A broken sibling library must fail; restore the exact file without reinstalling.
    removed = moved/"Library"/"kitchen.bin"
    safe = out/"withheld.bin"
    removed.rename(safe)
    try:
        r = invoke("--verify",1)
        require(r.returncode == 1 and "PASS" not in r.stdout and "Splat Apple:" in r.stderr,"Missing fixture")
    finally:
        safe.rename(removed)
    require(first==exercise() and verify(moved,record)==files and verify(source,record)==files,
            "Clean recovery failed")
    subprocess.run([sys.executable,"-IB",package/"src"/"check.py","--report",args.report.absolute(),
                    "--report-sha256",record["training"],"--build",source,"--out",out/"check.json"],
                   check=True,timeout=120)
    result = dict(status="PASS", package=args.package_pin, inventory=files, recovery=True, clean=first,
                  check=digest(out/"check.json"), source=digest(Path(__file__)), installed=bool(args.installed))
    (out/"receipt.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(digest(out/"receipt.json"))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package",type=Path,required=True)
    p.add_argument("--package-pin",required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--installed",type=Path)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
