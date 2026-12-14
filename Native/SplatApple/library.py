"""Export the two authenticated checkpoints and eight Phase 394 installed previews, CPU only."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration"))

import phase436_renderer_controls as control
from run_phase297_replay import check

coverage = control.coverage
read_verified = coverage.preview.read_verified


def library():
    """Authenticate the archive, recheck every rendered signature and return verified bytes."""
    with control.environment() as root:
        prior = control.prior
        report, folder, workers = control.archived(root / prior.REPORT, prior.REPORT_SHA, "394", coverage.jobs("394"))
        check(coverage.summarize(workers, "394") == report["matrix"], "Phase 394 matrix differs")
        files, catalog = {}, []
        for scene in ("room", "kitchen"):
            checkpoint, _, fixture = coverage.fixture(scene, root)
            model_sha = fixture["checkpoint_sha256"]
            files[f"{scene}.splat"] = read_verified(checkpoint, model_sha, 32 * 2**20)
            for worker in workers:
                job = worker["result"]["job"]
                if job["scene"] != scene:
                    continue
                installed = job["mode"] == "installed"
                process, rows, target = control.child(folder, worker, coverage.OBSERVER if installed else None)
                saved = worker["result"]["result"]
                check(saved["fixture"] == fixture and
                      coverage.verify_render(job, process, rows, fixture, target) == (saved["signatures"], saved["timing"]),
                      "Phase 394 preview verification failed")
                if not installed:
                    continue
                for index, case in enumerate(fixture["cases"]):
                    name = case["name"]
                    sig = saved["signatures"][name]
                    check(name == f"case-{index}", "Unexpected camera order")
                    files[f"{scene}-{index}.png"] = read_verified(target / name / "preview.png",
                                                                 sig["png_sha256"], 8 * 2**20)
                    catalog.append(dict(scene=scene, index=index, camera=case["camera"], width=case["size"][0],
                                        height=case["size"][1], step=coverage.SCENES[scene]["step"],
                                        interactions=sig["interactions"], checkpoint=model_sha,
                                        png=sig["png_sha256"], rgb=sig["decoded_sha256"]))
        check(len(catalog) == 8 and len(files) == 10 and "mlx.core" not in sys.modules, "Invalid CPU export")
        files["catalog.json"] = coverage.canonical(catalog)
        return files


def export(out):
    if os.path.lexists(out):
        raise FileExistsError(out)
    files = library()
    out.mkdir(mode=0o700)
    for name, data in files.items():  # Publish the catalog last.
        path = out / name
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_EXCL | os.O_CREAT, 0o600), "wb") as stream:
            stream.write(data)
        read_verified(path, sha256(data).hexdigest(), len(data))
    return sha256(files["catalog.json"]).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    print(export(parser.parse_args().out))
