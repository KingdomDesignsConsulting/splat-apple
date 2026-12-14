"""Check one complete Room exposure cycle with an independent cold restart."""
import os
import math
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_phase358_room_reliability as old
import run_phase468_room_reconstruction as supervisor
from qualification_common import HERE, digest, write_report, command
from run_phase297_replay import check
from run_phase337_prepared_process_restart import child, read, MODES
from run_phase338_prepared_resolution_capacity import check_events

STAGE = "498"
SCHEDULE = ((0,255), (0,239), (239,255), (255,255))
MODULE = supervisor.MODULE.rsplit(".", 1)[0] + ".run_phase498_workflow"
SOURCES = tuple(dict.fromkeys((*supervisor.SOURCES, *old.SOURCES, *old.EXTRA_SOURCES,
    "run_phase468_room_reconstruction.py", "run_phase358_room_reliability.py",
    "prepare_phase498_room.py", "prepare_phase358_room_reliability.py",
    "phase291_320/PHASE498_WORKFLOW.md", Path(__file__).name, "run_phase336_prepared_training.py",
    "run_phase338_prepared_resolution_capacity.py", "../../../../mlx_gs/pack_prepared_streamed.py",
    "../../../../mlx_gs/export_checkpoint_ply.py", "phase291_320/audit_phase475_room.py",
    "phase291_320/phase475_reconstruct.py")))
guard, lease = supervisor.guard, supervisor.lease


def inputs():
    root = Path(os.environ["ROOM498_PACK"]).resolve(strict=True)
    report, pack = root/"report.json", root/"packed"
    check(digest(report) == os.environ["ROOM498_PACK_SHA"], "Unreviewed Room preparation")
    r = read(report)
    desc, storage = pack/"descriptor.json", pack/"prepared"
    spec = read(desc)
    projection = r["initial_geometry"]["initial_projection"]
    check(r["cpu_validation"]["target_validation"] == "all_views" and projection["initial_gate"]
          and projection["interaction_cap"] == 2_000_000 and not projection["depth_spill_views"]
          and r["population"] == 6144 and r["phase"] == STAGE and r["status"] == "PASS" and r["registered_training_views"] == 255
          and r["staged_train_reads"] == 255 and r["ordered_omitted_train_names"] == []
          and r["development_reads"] == r["final_reads"] == r["training_updates"] == 0
          and r["audit_sha256"] == os.environ["ROOM498_AUDIT_SHA"] and r["target_bytes"] == 75202560
          and r["corrected_descriptor_sha256"] == digest(desc)
          and r["protocol_sha256"] == spec["protocol_sha256"] == digest(root/"protocol.json")
          and r["storage_manifest_sha256"] == spec["prepared_sha256"] == digest(storage/"manifest.json")
          and r["authored_receipt_sha256"] == digest(pack/"receipt.json")
          and r["preview_camera"] == "train-0251" and spec["version"] == 3
          and spec["backend"] == old.BACKEND and spec["size"] == [384,256] and spec["seed"] == 20402
          and sorted(spec["sampler_order"]) == list(range(255))
          and spec["views"] == [dict(id=f"train-{i:04d}",role="train") for i in range(255)],
          "Training split or preparation changed")
    return desc, storage, spec, r


def jobs(stage):
    check(stage == STAGE and old.GPU_CEILING == 15, "Unexpected schedule")
    _, _, spec, r = inputs()
    return [dict(stage=stage, kind="real", workload="repaired-room", density="6144x384x256",
                 block=i, mode=mode, seed=spec["seed"], gpu_ceiling=15,
                 descriptor_sha256=r["corrected_descriptor_sha256"],
                 prepared_sha256=r["storage_manifest_sha256"], preparation_sha256=os.environ["ROOM498_PACK_SHA"],
                 audit_sha256=r["audit_sha256"]) for i, mode in enumerate(MODES)]


def observe(block, path, argv):
    fd = lease.require_inherited_lease()
    check(0 <= block < 4 and not os.path.lexists(path), "Invalid observer request")
    start, end = SCHEDULE[block]
    hosts = [supervisor.host(start)]
    import mlx.core as mx
    from mlx_gs.training.deterministic_shape_keyfix import KeyfixShapeSession
    from mlx_gs import prepared_train_streamed, preview_checkpoint

    mx.set_cache_limit(supervisor.CACHE)
    original = KeyfixShapeSession.step
    samples, decisions = [], []
    scheduled = KeyfixShapeSession.scheduled_edit

    def at_boundary(session):
        import numpy as np
        from hashlib import sha256
        step_id = session.steps
        ids = session.ids.copy()
        lineage = session.parents.copy()
        original_next = session.next_id
        count = session.edits
        opacity = np.asarray(mx.sigmoid(session.params["opacities"]))[:, 0]
        check(step_id in (120,240) and np.isfinite(opacity).all() and
              session.policy.max_points == 6144 and session.policy.prune_opacity == .02,
              "Unexpected policy at boundary")
        prunable = int(np.count_nonzero(opacity < .02))
        event = scheduled(session)
        if event is None:
            check(len(ids)==6144 and prunable==0 and np.array_equal(session.ids,ids)
                  and np.array_equal(session.parents,lineage) and session.next_id==original_next
                  and session.edits==count and not np.any(np.asarray(session.score))
                  and not np.any(np.asarray(session.observations)), "Unexplained no-op")
        else:
            check_events([event], [step_id])
            check(session.edits==count+1 and event["before"]==len(ids)
                  and event["after"]==len(session.ids), "Unexpected edit")
        decisions.append(dict(step=step_id, before=len(ids), after=len(session.ids),
                              ids_before=sha256(ids.tobytes()).hexdigest(),
                              ids_after=sha256(session.ids.tobytes()).hexdigest(),
                              prunable=prunable, event=event, cumulative=session.edits))
        return event

    def step(session, target, camera):
        result = original(session, target, camera)
        i = session.steps
        check(i == start + len(samples) + 1 and i <= end, "Unexpected update")
        samples.append(dict(step=i, **supervisor.memory(mx)))
        if i % 20 == 0 and i < end:
            hosts.append(supervisor.host(i))
        return result

    entry = preview_checkpoint if block == 3 else prepared_train_streamed
    with patch.object(KeyfixShapeSession, "step", step), patch.object(KeyfixShapeSession, "scheduled_edit", at_boundary):
        check(entry.main(argv) == 0, "Training or preview failed")
    hosts.append(supervisor.host(end))
    check(fd == lease.require_inherited_lease() and len(samples) == end - start
          and mx.set_cache_limit(supervisor.CACHE) == supervisor.CACHE, "Exposure or lease changed")
    write_report(path, dict(module=entry.__name__, pid=os.getpid(), host=hosts, allocator=samples, decisions=decisions,
                            cache_limit_bytes=supervisor.CACHE, final_memory=supervisor.memory(mx)))


def validate(i, resources, pid):
    routes = ("mlx_gs.prepared_train_streamed",)*3 + ("mlx_gs.preview_checkpoint",)
    with patch.object(supervisor.room, "SCHEDULE", SCHEDULE), patch.object(supervisor, "ROUTES", routes):
        supervisor.validate(i, resources, pid)


def observed_child(directory, name, fd, module, argv):
    job, = [j for j in jobs(STAGE) if old.label(j) == name]
    i = job["block"]
    path = directory / f"{name}.resources.json"
    run = child(directory, name, fd, MODULE, ["--observe", str(i), str(path.resolve()), *argv])
    trace = read(path)
    check(trace["module"] == module, "Wrong public entry point")
    validate(i, trace, run["cli_pid"])
    return dict(run, resources=trace, resources_sha256=digest(path))


def train_cell(directory, name, out, job, fd, descriptor, storage, spec, camera, identity):
    mode = job["mode"]
    start, end = SCHEDULE[job["block"]]
    raw = job["descriptor_sha256"]
    argv = ["--descriptor", str(descriptor), "--descriptor-sha256", raw, "--prepared", str(storage),
            "--out", str(out), "--steps", str(end-start), "--preview-camera", camera]
    resume_sha = None
    if mode == "resumed":
        prefix, earlier = old.prior(directory, jobs(STAGE)[1])
        resume_sha = earlier["checkpoint_sha256"]
        argv += ["--resume", str(prefix / "model.splat"), "--resume-sha256", resume_sha]
    run = observed_child(directory, name, fd, "mlx_gs.prepared_train_streamed", argv)
    rec = read(out / "receipt.json")
    header, arrays = old.codec.load(out / "model.splat", identity)
    frame = read(out / "preview.json")
    decisions = run["resources"]["decisions"]
    check([d["step"] for d in decisions]==[x for x in (120,240) if start<x<=end]
          and [d["event"] for d in decisions if d["event"] is not None]==rec["events"]
          and decisions[-1]["after"]==rec["population"], "Scheduled boundary lost")
    check_events(rec["events"], [d["step"] for d in decisions if d["event"] is not None])
    expected_edits = len(rec["events"]) + (earlier["edits"] if mode=="resumed" else 0)
    check(rec["version"] == 3 and rec["backend"] == old.BACKEND and rec["training_descriptor_sha256"] == raw and
          rec["target_validation"] == "consumed_views" and rec["training_views"] == len(spec["views"]) and
          rec["prepared_sha256"] == spec["prepared_sha256"] and rec["protocol_sha256"] == spec["protocol_sha256"] and
          rec["start_step"] == start and rec["step"] == header["steps"] == end and rec.get("resume_sha256") == resume_sha and
          rec["seed"] == header["runtime"]["seed"] == spec["seed"] and 128 <= rec["population"] == header["population"] <= 6144 and
          header["runtime"]["sampler_order"] == spec["sampler_order"] and rec["view_indices"] == spec["sampler_order"][start:end] and
          rec["edits"] == header["runtime"]["edits"] == expected_edits == decisions[-1]["cumulative"] and
          rec["checkpoint_sha256"] == digest(out / "model.splat") and len(arrays) == 19 and math.isfinite(rec["last_loss"]) and
          0 < rec["training_seconds"] <= run["wall_seconds"] and
          frame["version"] == 2 and frame["renderer"] == old.preview.KEYFIX_RENDERER and frame["identity"] == identity and
          frame["camera"]["id"] == camera and frame["camera"]["role"] == "train" and
          frame["camera"]["size"] == spec["size"] and frame["checkpoint_sha256"] == rec["checkpoint_sha256"] and
          rec["preview_descriptor_sha256"] == digest(out / "preview.json"),
          "Room corrected training checkpoint, view order, edit or preview mismatch")
    if mode == "resumed":
        full, ref = old.prior(directory, jobs(STAGE)[0])
        check(all(rec[key] == ref[key] for key in ("checkpoint_sha256", "preview_frame_sha256", "preview_descriptor_sha256",
                                                   "last_loss")) and
              earlier["events"] + rec["events"] == ref["events"] and
              (full / "model.splat").read_bytes() == (out / "model.splat").read_bytes(),
              "Room uninterrupted and resumed results differ")
        ref_header, ref_arrays = old.codec.load(full / "model.splat", identity)
        check(header == ref_header and arrays.keys() == ref_arrays.keys() and
              all(tensor.tobytes() == ref_arrays[key].tobytes() for key, tensor in arrays.items()), "Room codec state differs")
    fields = ("preview_descriptor_sha256", "preview_frame_sha256", "events", "view_indices", "training_seconds", "last_loss",
              "preview_interactions", "population", "edits", "start_step", "step")
    return run, rec, dict(tensor_count=len(arrays), **{k: rec[k] for k in fields})


def summarize(rows, stage):
    results = old.indexed(rows, jobs(stage))
    from phase147_evidence import identity
    children = [results[identity(job)]["result"] for job in jobs(stage)]
    for i, run in enumerate(children):
        validate(i, run["resources"], run["cli_pid"])
        check(run["lease_inherited"] and run["returncode"] == 0, "Child failed")
    a, prefix, b, preview = children
    check(len({r[k] for r in children for k in ("worker_pid","cli_pid")}) == 8 and
          sorted(a["view_indices"]) == list(range(255)) and
          prefix["view_indices"] + b["view_indices"] == a["view_indices"] and
          prefix["events"] + b["events"] == a["events"] and
          prefix["resources"]["decisions"] + b["resources"]["decisions"] == a["resources"]["decisions"] and
          a["checkpoint_sha256"] == b["checkpoint_sha256"] == preview["checkpoint_sha256"] and
          a["preview_frame_sha256"] == b["preview_frame_sha256"] == preview["preview_frame_sha256"] and
          all(0 < r["preview_interactions"] <= 2_000_000 for r in (a,prefix,b)) and
          preview["render"]["device"] == "Apple M4" and
          preview["render"]["interactions"] == b["preview_interactions"], "Inconsistent workflow")
    return dict(train_views=255, updates=510, endpoint=255, exact_recovery=True, endpoint_fields=19,
                observed_processes=4, dev_reads=0, final_reads=0, rows=children)


def main():
    if sys.argv[1:2] == ["--observe"]:
        return observe(int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
    parser = old.parser()
    parser.add_argument("--cpu-preflight", action="store_true")
    args = parser.parse_args()
    check(not os.path.lexists(args.out) and args.resume_from is None and args.stop_after is None and
          (args.worker or args.reference is None), "Require four fresh supervised jobs")
    hashes = {k: digest(HERE/k) for k in SOURCES}
    matrix = jobs(STAGE)
    if args.cpu_preflight:
        check(not args.attest_m4 and not args.worker, "CPU only")
        from mlx_gs.prepared_train_streamed import open_prepared
        desc, storage, spec, _ = inputs()
        with open_prepared(desc, digest(desc), storage) as (d, arrays):
            check(d == spec and "mlx.core" not in sys.modules, "Descriptor changed or native import")
            arrays["targets"].validate_all()
        write_report(args.out, dict(status="PASS", phase=STAGE, jobs=matrix, source_sha256=hashes))
        return 0
    if args.worker:
        check(read(args.out.parent/"manifest.json")["scripts"] == hashes, "Worker source changed")
        with patch.multiple(old, STAGE=STAGE, END=255, jobs=jobs, inputs=inputs,
                            train_cell=train_cell, child=observed_child):
            return old.worker(args)
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(args.attest_m4 and rc == 0 and cpu.strip() == "Apple M4", "Attested M4 required")
    preflight = Path(os.environ["ROOM498_PREFLIGHT"])
    check(digest(preflight) == os.environ["ROOM498_PREFLIGHT_SHA"] and
          read(preflight) == dict(status="PASS", phase=STAGE, jobs=matrix, source_sha256=hashes),
          "Review the CPU preflight first")
    with (patch.object(lease, "LEGACY", guard.LEGACY),
          patch.object(lease, "legacy_pids", guard.campaign_legacy_pids),
          patch.object(old.admission, "CEILING", 15),
          patch.object(old.training_lease, "stable_gate", guard.admission)):
        return old.campaign(args, STAGE, Path(__file__).name, jobs, summarize, SOURCES)


if __name__ == "__main__":
    raise SystemExit(main())
