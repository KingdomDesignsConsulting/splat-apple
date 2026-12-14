"""One indivisible, counterbalanced Kitchen pair per invocation. Never reuse a partial pair."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
from struct import pack
from time import sleep
from unittest.mock import patch

import phase140_gpu_lease as lease
import phase412_gpu_admission as guard
import phase426_kitchen_oracle as reference
import run_phase412_kitchen_sustained_filter as sustained
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase140_143 import label
from run_phase297_replay import check
from run_phase337_prepared_process_restart import child, read

STAGES = {20402: "427", 20403: "428"}
ORDERS = (("compact", "fixed"), ("fixed", "compact"), ("compact", "fixed"))
ORACLES = {20402: "15aeea1e55360149e95eda2c33a7b2a1446383ee55d517b06cada2bc09074292",
           20403: "9cd234693c4060143c650743496eb6a8689980fd0b802f507d21bdfc624b4c42"}
P412_SHA = "cd22b48ac2547eff1526cf7879be332996809cb3f1c4b2037d97885b08a48a7f"
MODULE = sustained.MODULE.rsplit(".", 1)[0] + ".phase427_observe_quality"
SOURCES = tuple(dict.fromkeys((Path(__file__).name, "phase291_320/phase427_observe_quality.py",
                              *reference.SOURCES, *sustained.SOURCES)))
supervisor = sustained.supervisor
training = reference.training
kitchen = reference.kitchen


def approved(seed):
    oracle = reference.oracle(seed)
    check(reference.fingerprint(oracle[0]) == ORACLES[seed], "Phase 426 lookup changed")
    matrix, _, workers = reference.archived(reference.RESULTS / "phase412-kitchen-20261214-083443.json",
                                            P412_SHA, "412", 6)
    check(sustained.summarize([r["result"]["result"] for r in workers]) == matrix and
          matrix["exact_gate"] and matrix["cost_gate"] and matrix["jitter_gate"] and
          all(row["result"]["job"]["filter_proof"] == sustained.fixed.cpu_preflight() and
              row["result"]["job"]["shader_sha256"] == sustained.prior.TILE_SHA for row in workers),
          "Qualified filter or subgroup route changed")
    return oracle


def jobs(seed, series, prior_shas, oracle):
    pair = len(prior_shas) + 1
    check(re.fullmatch(r"[A-Za-z0-9_-]{1,48}", series) and 1 <= pair <= 3 and
          len(set(prior_shas)) == len(prior_shas) and
          all(re.fullmatch(r"[0-9a-f]{64}", value) for value in prior_shas) and kitchen.GPU_CEILING == 15,
          "Invalid series, predecessor chain or ceiling")
    proof = oracle[0]
    _, storage, spec, _ = reference.fixture(seed)
    return [dict(stage=STAGES[seed], kind="real", workload="kitchen-quality", scene="kitchen",
                 density="4096x640x480", block=index, mode=f"p{pair}-{route}", seed=seed, start=0, end=600,
                 series=series, pair=pair, route=route, prior_sha256=list(prior_shas), gpu_ceiling=15,
                 oracle_sha256=ORACLES[seed], phase412_sha256=P412_SHA, filter_proof=sustained.fixed.cpu_preflight(),
                 shader_sha256=sustained.prior.TILE_SHA, descriptor_sha256=proof["descriptor_sha256"],
                 geometry_sha256=read(storage / "manifest.json")["geometry_sha256"],
                 prepared_sha256=spec["prepared_sha256"], initial_state_sha256=proof["initial_state_sha256"])
            for index, route in enumerate(ORDERS[pair - 1])]


def inspect(directory, job, process, oracle):
    proof, _, saved, control_path = oracle
    name = label(job)
    out = directory / (name + ".private")
    archive = directory / (name + ".archive")
    trace_path = directory / (name + ".telemetry.json")
    trace = read(trace_path)
    sustained.verify_dispatch(trace, job["route"], 0, 600)
    descriptor, storage, spec, fixture = reference.fixture(job["seed"])
    with reference.second.bound_kitchen(descriptor, storage, spec, fixture):
        initial = training.initial_state(descriptor, storage)
        identity = kitchen.checkpoint_identity(kitchen.V4)
        receipt, _, _ = kitchen.read_training(out, spec, identity, 0, 600, None, process["wall_seconds"])
        envelope = training.read_archive(archive, job, initial)
        checks = training.compare_archives(control_path, saved, archive, envelope, identity)
    rows = envelope["rows"]
    checkpoint = out / "model.splat"
    check(process["module"] == MODULE and process["lease_inherited"] and process["returncode"] == 0 and
          process["stdout_sha256"] == digest(directory / (name + ".stdout.json")) and
          process["stderr_sha256"] == digest(directory / (name + ".stderr.log")) and
          receipt == read(directory / (name + ".stdout.json")) and
          envelope["campaign_phase"] == int(job["stage"]) and
          trace["pid"] == process["cli_pid"] and trace["start"] == 0 and trace["end"] == 600 and
          trace["persistent_filter_bytes"] == 264 and
          trace["cache_limit_bytes"] == trace["ending_cache_limit_bytes"] == 6 * 2**30 and
          len(trace["host_probe_ns"]) == 30 and min(trace["host_probe_ns"]) > 0 and
          all(trace[k] == saved["telemetry"][k] for k in ("view_indices", "active_steps", "pullback_steps")) and
          trace["view_indices"] == receipt["view_indices"] and receipt["events"] == saved["events"] and
          receipt["preview_frame_sha256"] == saved["preview_frame_sha256"] and
          receipt["preview_descriptor_sha256"] == saved["preview_descriptor_sha256"] and
          sha256(pack("<f", receipt["last_loss"])).hexdigest() == saved["last_loss_sha256"] and
          len(checks) == 11 and all(c["exact"] for c in checks) and
          [rows[0]["state_sha256"], *[r["checkpoint_sha256"] for r in rows[1:]]] == proof["identities"] and
          (archive / rows[-1]["checkpoint"]).read_bytes() == checkpoint.read_bytes() and
          envelope["filter_setup_ns"] == trace["filter_setup_ns"] > 0 and
          envelope["training_seconds"] == receipt["training_seconds"] + trace["filter_setup_ns"] / 1e9 and
          envelope["training_seconds"] + envelope["archive_capture_excluded_seconds"] <= process["wall_seconds"],
          "Fresh trajectory, exposure, edits, times or score identity differed")
    arm = dict(pair=job["pair"], route=job["route"], training_seconds=envelope["training_seconds"],
               worker_wall_seconds=process["wall_seconds"], filter_setup_ns=trace["filter_setup_ns"],
               observations=[dict(step=row["step"], score_id=key, observed_seconds=row["observed_seconds"])
                             for row, key in zip(rows, proof["identities"], strict=True)])
    return dict(process=process, arm=arm, telemetry_sha256=digest(trace_path), receipt_sha256=digest(out / "receipt.json"),
                archive_sha256=digest(archive / "archive.json"), exact_grid=checks, dispatch=trace["dispatch"],
                host_probe_ns=trace["host_probe_ns"], combined_pause_seconds=envelope["archive_capture_excluded_seconds"],
                edit_steps=[event["step"] for event in receipt["events"]], exposures=len(trace["view_indices"]),
                active_count=len(trace["active_steps"]), development_reads=0, final_reads=0)


def worker(args):
    fd = lease.require_inherited_lease()
    job = json.loads(args.worker)
    directory = args.out.parent
    try:
        oracle = approved(job["seed"])
        wheels = read(directory / "wheel_cache_manifest.json")
        check(job in jobs(job["seed"], job["series"], job["prior_sha256"], oracle) and
              wheels == read(HERE / supervisor.WHEELS) and not wheels["missing"],
              "Unexpected job or dependency wheels")
        name = label(job)
        descriptor, storage, spec, fixture = reference.fixture(job["seed"])
        with reference.second.bound_kitchen(descriptor, storage, spec, fixture):
            argv = [str(job["seed"]), job["route"], directory / (name + ".archive"),
                    directory / (name + ".telemetry.json"), "--", *kitchen.base_args(descriptor, storage),
                    "--out", directory / (name + ".private"), "--steps", "600", "--preview-camera", kitchen.CAMERA]
        process = child(directory, name, fd, MODULE, argv)
        result = inspect(directory, job, process, oracle)
        check(lease.require_inherited_lease() == fd, "Lost worker lease")
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=supervisor.hash_inventory(inventory()), result=result,
                               output_checksums={"result": reference.fingerprint(result)}))
    return 0


def quality(arms, means):
    # Reuse the pinned numerical decision without assigning legacy labels to the measured routes.
    slots = {"compact": "v4", "fixed": "loss-three"}
    decision = reference.scorer.quality_decision([dict(a, route=slots[a["route"]]) for a in arms], means)
    names = {v: k for k, v in slots.items()}

    def rename(value):
        if isinstance(value, dict):
            return {names.get(k, k): rename(v) for k, v in value.items()}
        if isinstance(value, list):
            return [rename(x) for x in value]
        return names.get(value, value)

    return rename(decision)


def summarize(rows, matrix, history, oracle):
    ordered = sorted(supervisor.indexed(rows, matrix).values(), key=lambda r: r["job"]["block"])
    check([row["job"] for row in ordered] == matrix and
          len({r["result"]["process"][key] for r in ordered for key in ("worker_pid", "cli_pid")}) == 4 and
          all(row["result"]["arm"]["route"] == row["job"]["route"] and
              row["output_checksums"] == {"result": reference.fingerprint(row["result"])}
              for row in ordered),
          "Unexpected pair identity")
    arms = history + [row["result"]["arm"] for row in ordered]
    check(len(arms) == 2 * matrix[0]["pair"], "Incomplete predecessor chain")
    decision = quality(arms, oracle[0]["means"]) if len(arms) == 6 else None
    return dict(exact_gate=True, fresh_workers=2, verified_prior_pairs=len(history)//2, arms=arms,
                quality=decision, oracle_sha256=matrix[0]["oracle_sha256"], seed=matrix[0]["seed"],
                series=matrix[0]["series"], development_reads=0, final_reads=0)


def history(seed, series, previous, oracle):
    shas, arms = [], []
    runtime = None
    for sha, path in previous:
        matrix = jobs(seed, series, shas, oracle)
        recorded, directory, workers = reference.archived(Path(path), sha, STAGES[seed], 2)
        archived = read(Path(path))
        check(all(name in archived["manifest"]["scripts"] for name in SOURCES),
              "Prior pair source inventory incomplete")
        env = archived["runtime_dependency_sha256"]
        check(runtime in (None, env), "Pair dependency inventory changed")
        runtime = env
        check(recorded == summarize(workers, matrix, arms, oracle), "Prior summary differs")
        for row in workers:
            job = row["result"]["job"]
            result = row["result"]["result"]
            check(result == inspect(directory, job, result["process"], oracle), "Prior trajectory readback differs")
        arms = recorded["arms"]
        shas.append(sha)
    return shas, arms


def main():
    cli = supervisor.parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    cli.add_argument("--seed", type=int, choices=STAGES)
    cli.add_argument("--series")
    cli.add_argument("--pair", type=int, choices=(1, 2, 3))
    cli.add_argument("--prior", nargs=2, action="append", default=[], metavar=("SHA256", "REPORT"))
    args = cli.parse_args()
    check(not os.path.lexists(args.out), "Fresh output required")
    if args.worker:
        return worker(args)
    check(args.seed in STAGES and args.series and len(args.prior) + 1 == args.pair and
          args.resume_from is None and args.stop_after is None, "Supply a complete ordered pair history")
    seed, series = args.seed, args.series
    oracle = approved(seed)
    shas, arms = history(seed, series, args.prior, oracle)
    matrix = jobs(seed, series, shas, oracle)
    if args.cpu_preflight:
        write_report(args.out, dict(status="PASS", phase=STAGES[seed], jobs=matrix, image_reads=0,
                                   verified_prior_pairs=len(shas),
                                   source_sha256={name: digest(HERE / name) for name in SOURCES}))
        return 0
    def finish(rows, stage):
        check(stage == STAGES[seed], "Unexpected pair stage")
        if args.prior:
            expected = read(Path(args.prior[-1][1]))["runtime_dependency_sha256"]
            check(all(r["result"]["dependency_inventory_sha"] == expected for r in rows),
                  "Cross-pair native dependency inventory differs")
        return summarize(rows, matrix, arms, oracle)

    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(args.attest_m4 and rc == 0 and cpu.strip() == "Apple M4", "Verified Apple M4 host required")
    with (patch.object(lease, "LEGACY", guard.LEGACY), patch.object(lease, "legacy_pids", guard.campaign_legacy_pids),
          patch.object(supervisor.admission, "CEILING", 15),
          patch.object(supervisor.training_lease, "stable_gate", guard.admission)):
        return supervisor.campaign(args, STAGES[seed], Path(__file__).name, lambda stage: matrix,
                                   finish, SOURCES)


if __name__ == "__main__":
    raise SystemExit(main())
