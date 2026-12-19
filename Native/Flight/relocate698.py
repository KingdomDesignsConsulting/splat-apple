"""Verify the staged appearance update independently using a relocated disposable package."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import shutil
from tempfile import TemporaryDirectory

import negative696 as negative
import versions695 as retained


PACKAGE = "c59c9cc706c9d72bd69755cb64e6f4591a6b2038850ee0484ab8082b8bbdd384"
NEGATIVE = "079e0d30c2dcf29e6d3ac11ac8034a562c2bc06a7b365a31b8d55269cc6a0218"
RETAINED = "9661f35db647d424ef3bfefd9e6ea84c260e7e03bf01f9f2510fe1c86623d11e"
BUILDER = "ee27a92d7af47e8f73dc54ad17e90da64e65aa6bf276fcf48993216f479524b1"
BIN = negative.BIN


def validate_versions(results, build):
    manifests = {}
    for name,pin in retained.PINS.items():
        path=results/name
        retained.check(retained.digest(path)==pin,"Exact historical receipt")
        row=json.loads(path.read_bytes())
        if 'versions' in row:
            manifests.update(row['versions'])
        else:
            manifests[row.get('name',row.get('build'))]=row['manifest']
    retained.check(len(manifests)==8,"Historical preview population")
    for name,expected in manifests.items():
        retained.check(retained.inventory(build/name)==expected,"Installed package drift")
    return manifests


def main(a):
    os.umask(0o077)
    check,digest = retained.check,retained.digest
    check(digest(Path(negative.__file__))==NEGATIVE and digest(Path(retained.__file__))==RETAINED,
          "Frozen audit helpers")
    check(digest(a.package / "receipt.json")==PACKAGE,"Exact candidate receipt")
    review=json.loads((a.package / "receipt.json").read_bytes())
    check(review["status"]=="PASS" and review["gate"] and review["generator"]==BUILDER and not review["gpu"],
          "CPU-qualified candidate")
    original=validate_versions(a.results,a.build)
    staged=a.package / "Build"
    expected=dict(review["inventory"]["bundle"])
    expected.update({"Library/"+k:v for k,v in review["library_hashes"].items()})
    pins=("let pins: [String: String] = [\n"+"\n".join(f'    "{name}": "{pin}",' for name,pin in
          sorted(review["library_hashes"].items()))+"\n]\n").encode()
    checks=[BIN,"Splat Apple.app/Contents/Info.plist",*sorted(k for k in expected if k.startswith("Library/"))]
    checksums="".join(expected[k]+"  "+k+"\n" for k in checks).encode()
    expected["Checks/Pins.swift"]=sha256(pins).hexdigest()
    expected["Checks/sha256.txt"]=sha256(checksums).hexdigest()
    check(retained.inventory(staged)==expected,"Complete staged package differs")
    a.out.mkdir(mode=0o700)
    rejects={}
    with TemporaryDirectory(dir=a.out) as location:
        root=Path(location)
        control=root/"Relocated package with spaces"
        shutil.copytree(staged,control)
        check(retained.inventory(control)==expected,"Relocation bytes")
        signature=subprocess.run(["/usr/bin/codesign","--verify","--strict","--deep",control/negative.APP],
                                 timeout=20,capture_output=True)
        check(signature.returncode==0,"Relocated signature")
        verify=negative.invoke(control)
        check(verify.returncode==0 and verify.stdout.strip().splitlines()==negative.EXPECTED,"Relocated --verify")
        nav=subprocess.run([str(control/BIN),"--navigation-test"],cwd=root,capture_output=True,text=True,timeout=50)
        check(nav.returncode==0 and nav.stdout.strip()=="PASS navigation","Relocated navigation")
        for case in negative.CASES:
            scratch=root/case
            negative.copy(control,scratch)
            negative.mutate(scratch,case)
            rejected=negative.invoke(scratch)
            check(rejected.returncode==1 and "PASS verify" not in rejected.stdout,"Unexpected accepted invalid input")
            rejects[case]=rejected.returncode
            shutil.rmtree(scratch)
        check(retained.inventory(control)==expected and negative.invoke(control).returncode==0,"Recovery after rejection")
    check(retained.inventory(staged)==expected and validate_versions(a.results,a.build)==original,"Historical or staged mutation")
    report=dict(status="PASS",phase=698,source=digest(Path(__file__)),package=PACKAGE,binary=review["binary"],
                files=len(expected),signature="PASS",navigation="PASS",negative_exit_codes=rejects,
                historical_versions=len(original),historical_files=sum(len(v) for v in original.values()),
                installed_writes=0,gpu=False)
    path=a.out/"report.json"
    with path.open("x") as stream:
        json.dump(report,stream,sort_keys=True,indent=2);stream.write("\n")
    print(digest(path))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("package","results","build","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    main(parser.parse_args())
