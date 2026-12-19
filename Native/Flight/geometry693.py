"""Independently check the chosen Living Room fit's fields and qualification evidence."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


PINS = {
    683: "c08f6905a2e9893092ac83bc47ee463ffe3b9cf08ae8e5a214ff7f529138f7bb",
    684: "40ddb7c17e60de3aec6175875f0c84730da4d3fdb066d939faa2438501cf9a62",
    685: "99e7d16e93c175b2180594a3f881d9b66bd7ff71b15d2e5ee3f5ac04ba62250e",
    686: "e60c7b011def499b77e5a5aff2efd9c1fd585bf5aab6775c7eee32849d3ce178",
    687: "7719bd850dc428dbd861875fc4c49b883ce005ed2f4eb4f4706413574a75ef50",
    688: "d852314273dff295e98ca64233bac14fbdbbf1b4e1fa1441fd98f38fdc085939",
    689: "912a71b36da2875bb601c83de4221f88f71f8f7d69e446ca96b039a139bb8a5a",
    690: "866c21930980d2e2ea6f952d520da9f4a3c8224f4c227c999dc7e1a149b46e6c",
}
BASE = "cb893af5587f577577b38878c4f4fa85660b57279e49eef18a56a9732f56f207"


def check(value, reason):
    if not value:
        raise ValueError(reason)


def digest(path):
    check(path.is_file() and not path.is_symlink(), "Expected regular file")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path, pin):
    check(digest(path) == pin, "Exact receipt changed")
    return json.loads(path.read_bytes())


def identity(score):
    return [(r["index"],r["photo"]) for r in score["rows"]]


def check_score(score, indices):
    rows = score["rows"]
    check([r["index"] for r in rows] == indices, "Evaluation subset")
    mean = lambda key: np.mean([r[key] for r in rows])
    check(np.isclose(score["psnr"], -10*np.log10(mean("mse")), rtol=0, atol=1e-10) and
          all(np.isclose(score[k], mean(k), rtol=0, atol=1e-10) for k in ("ssim", "coverage_half")),
          "Aggregate score mismatch")


def main(a):
    os.umask(0o077)
    reports = {k: read(next(a.results.glob(f"phase{k}-appearance-*/report.json")), v) for k,v in PINS.items()}
    part = reports[683]["partition"]
    check(len(set(part["development"] + part["refine"] + part["confirmation"])) == 120,
          "Training partition overlap")
    base = read(a.base / "report.json", BASE)
    check(digest(a.base / "living-room.bin") == base["output"] and
          digest(a.base / "cameras.json") == base["cameras"], "Base artifacts")
    for n, r in reports.items():
        check(r["status"] == "PASS" and r["phase"] == n and r["base"] == BASE and r["partition"] == part and
              not r["gpu"] and not r["flythrough_reads"], "Appearance provenance")
        if n in range(685,689):
            check(set(r["train_indices"]) == set(part["refine"]) and r["confirmation_reads"] == 0,
                  "Additional fitting scope")
            check(digest(next(a.results.glob(f"phase{n}-appearance-*/living-room.bin"))) == r["model"],
                  "Arm binary")
        for key in ("dev384", "dev640", "baseline", "candidate_scores"):
            if key in r:
                check_score(r[key], part["confirmation"] if n == 690 else part["development"])
    threshold = reports[683]["dev640"]
    candidates = []
    for phase in range(685,689):
        score = reports[phase]["dev640"]
        check(identity(score) == identity(threshold), "Dev sample identities")
        if score["psnr"] >= threshold["psnr"]+.05 and score["ssim"] >= threshold["ssim"]-.005 and \
           score["coverage_half"] >= threshold["coverage_half"]-.01:
            candidates.append((score["psnr"], -phase))
    sel, conf = reports[689], reports[690]
    check(candidates and sel["chosen"] == -max(candidates)[1] == conf["chosen"] and
          sel["model"] == conf["candidate"], "Selected arm identity")
    old, new = conf["baseline"], conf["candidate_scores"]
    check(identity(old) == identity(new) and conf["promotion_gate"] and new["psnr"] >= old["psnr"]+.05 and
          new["ssim"] >= old["ssim"]-.005 and new["coverage_half"] >= old["coverage_half"]-.01,
          "Confirmation promotion gate")
    check(digest(a.candidate / "living-room.bin") == sel["model"] and
          digest(a.candidate / "living-room.ply") == sel["ply"], "Candidate export identity")
    base_rows = np.fromfile(a.base / "living-room.bin", "<f4").reshape(-1,16)
    rows = np.fromfile(a.candidate / "living-room.bin", "<f4").reshape(-1,16)
    check(rows.shape == base_rows.shape == (147442,16) and np.isfinite(rows).all() and
          np.array_equal(rows[:,:4], base_rows[:,:4]) and np.all((rows[:,4:8]>=0)&(rows[:,4:8]<=1)),
          "Valid shape, position and color")
    cov = np.zeros((len(rows),3,3))
    cov[:,range(3),range(3)] = rows[:,8:11]
    cov[:,(0,0,1),(1,2,2)] = rows[:,12:15]
    cov[:,(1,2,2),(0,0,1)] = rows[:,12:15]
    eig = np.linalg.eigvalsh(cov)
    check(eig.min() > 0, "Positive definite covariance")
    with (a.candidate / "living-room.ply").open("rb") as stream:
        for _ in range(40):
            if stream.readline() == b"end_header\n":
                break
        else:
            raise ValueError("PLY header")
        ply = np.fromfile(stream,"<f4").reshape(-1,17)
    check(len(ply)==len(rows) and np.array_equal(ply[:,:3],rows[:,:3]) and
          np.allclose(ply[:,6:9]*.28209479177387814+.5,rows[:,4:7],rtol=0,atol=2e-7) and
          np.allclose(1/(1+np.exp(-ply[:,9])),rows[:,7],rtol=0,atol=1.1e-5),"PLY position/RGB/alpha")
    rot=Rotation.from_quat(ply[:,[14,15,16,13]].astype(float)).as_matrix()
    reconstructed=(rot*np.exp(2*ply[:,None,10:13].astype(float)))@np.swapaxes(rot,1,2)
    check(np.allclose(np.diagonal(reconstructed,axis1=1,axis2=2), rows[:,8:11],rtol=1e-5,atol=1e-10) and
          np.allclose(reconstructed[:,(0,0,1),(1,2,2)],rows[:,12:15],rtol=2e-5,atol=2e-9), "PLY covariance")
    report = dict(status="PASS", phase=693, source=digest(Path(__file__)), inputs=PINS, chosen=sel["chosen"],
                  model=sel["model"], ply=sel["ply"], cameras=base["cameras"], rows=len(rows), unchanged_positions=True,
                  min_cov_eigenvalue=float(eig.min()), changed_rgb=int(np.any(rows[:,4:7]!=base_rows[:,4:7],axis=1).sum()),
                  changed_alpha=int((rows[:,7]!=base_rows[:,7]).sum()), changed_covariance=int(np.any(rows[:,8:15]!=base_rows[:,8:15],axis=1).sum()),
                  confirmation_delta_psnr=new["psnr"]-old["psnr"], confirmation_delta_ssim=new["ssim"]-old["ssim"],
                  confirmation_delta_coverage=new["coverage_half"]-old["coverage_half"], gpu=False, target_files_opened=0)
    a.out.mkdir(mode=0o700)
    path = a.out / "report.json"
    with path.open("x") as file:
        json.dump(report,file,sort_keys=True,indent=2); file.write("\n")
    print(digest(path))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("results", "base", "candidate", "out"):
        parser.add_argument("--"+name,type=Path,required=True)
    main(parser.parse_args())
