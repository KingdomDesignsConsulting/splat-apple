"""Verify proposed below-cutoff omissions on two retained native projected lists."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np

import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase297_replay import check, resource
from run_phase334_kitchen_final import GPU_CEILING, shared_admission

DOC = HERE / "phase291_320"
sys.path.insert(0, str(DOC))
from audit_phase370_alpha_pruning import BATCH, TILE, classify, tile_rectangles


STAGE = "372"
CACHE = 6 * 2**30
LIVE_CACHE_LIMIT = 13 * 2**30
REPORT_368 = "56bf2861fde5862a2bc2ec8d7eb1166ad5d4f278e06b7dd9c539ffc9959f783c"
CAPTURES = {
    "kitchen": ("09b30d3bf1bc0d7b7b9ab6b5f59804995c7bceaf043e941e82d24933c11de1a8", (640, 480), 668797, 880, 1),
    "room": ("712466a6e91eb519dc0dd031b57ac33c859c7be8225a5ca96d38b7a36afffe5a", (384, 256), 64085, 310, 16),
}
PROVENANCE = {
    "phase291_320/phase368_real_scene_mean_vjp_readback.json": "b66960b0a417fe0afc5dca8e225829c53ae7e0f1308c982f6e3f8e69479d93ef",
    "phase291_320/phase370_alpha_pruning_readback.json": "42dc232c501c9872ab2648a5edbcb5e41ba92fdbacadadde291625e0377410e9",
    "phase291_320/audit_phase370_alpha_pruning.py": "24af3de5b44a104e24c62bffa455cdc8474e845a4e406b6e502dee820edb7483",
    "../../../../mlx_gs/renderer/projected_metal.py": "e1ada0a3073a8d2d325986bd8873051e9ba498e4db89dc242eece462a195b706",
}
CONTRACT = "phase291_320/PHASE372_NATIVE_ALPHA_OMISSION_CONTRACT.md"
PREFLIGHT = "phase291_320/phase372_cpu_preflight.json"
PREFLIGHT_SHA = "630c0cef7e0ddb8881b27367946a79ab855fa2d6a56970e7e35e9e390098d6d1"
FIELDS = ("means", "conics", "opacities", "colors")
ALPHA_PROBE = """  // One thread audits every in-bounds pixel of one proposed interaction.
    uint gid = thread_position_in_grid.x;
    if (gid >= spec[3]) return;
    uint width = spec[0], height = spec[1], tile_size = spec[2];
    uint columns = (width + tile_size - 1) / tile_size;
    uint tile = uint(entries[2*gid]), row = uint(entries[2*gid+1]);
    uint left = (tile % columns)*tile_size, top = (tile / columns)*tile_size;
    uint right = min(width, left + tile_size), bottom = min(height, top + tile_size);
    float peak = 0.0f;
    int not_below = 0, tested = 0, nonfinite = 0;
    for (uint y = top; y < bottom; ++y) {
        for (uint x = left; x < right; ++x) {
            float a = alpha_for(int(row), float2(x,y), means, conics, opacity);
            tested += 1;
            not_below += int(!(a < 1.0f/255.0f));
            nonfinite += int(!isfinite(a));
            peak = max(peak, a);
        }
    }
    maximum_alpha[gid] = peak;
    counts[3*gid] = tested;
    counts[3*gid+1] = not_below;
    counts[3*gid+2] = nonfinite;
"""


def array_sha(array):
    return sha256(array.tobytes()).hexdigest()


def input_report():
    report = Path(os.environ["PHASE372_PHASE368_REPORT"]).resolve(strict=True)
    proof = json.loads((DOC / "phase368_real_scene_mean_vjp_readback.json").read_bytes())
    check(digest(report) == REPORT_368 and proof["report_sha256"] == REPORT_368 and
          json.loads(report.read_bytes())["status"] == "PASS", "Unexpected Phase 368 evidence")
    return report.with_name(report.stem + "_artifacts")


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15 and
          all(digest(HERE / path) == expected for path, expected in PROVENANCE.items()),
          "Phase 372 source or admission policy differs")
    archive = input_report()
    for name, (checksum, _, _, _, _) in CAPTURES.items():
        fixture = archive / f"phase368_{name}_native.npz"
        check(0 < fixture.stat().st_size <= 16 * 2**20 and digest(fixture) == checksum,
              "Unexpected native-projection capture")
    return [dict(stage=stage, kind="real", workload="native-alpha-omission", density="two-projected-captures", block=0,
                 mode="exact-native-shader-and-forward", seed=368, gpu_ceiling=GPU_CEILING,
                 source_report_sha256=REPORT_368)]


def native_plan(archive, name):
    _, (width, height), expected_interactions, stable, expected_witness = CAPTURES[name]
    with np.load(archive / f"phase368_{name}_native.npz", allow_pickle=False) as source:
        data = {key: source[key] for key in (*FIELDS, "ids", "offsets", "stable_ids")}
    means, conics, opacity, colors = [data[key] for key in FIELDS]
    ids, offsets = data["ids"], data["offsets"]
    n = len(means)
    columns, rows = (width+TILE-1)//TILE, (height+TILE-1)//TILE
    check(n == 4096 and [value.shape for value in (means, conics, opacity, colors)] ==
          [(n, 2), (n, 2, 2), (n, 1), (n, 3)] and all(
              value.dtype == np.float32 and np.isfinite(value).all() for value in (means, conics, opacity, colors)) and
          ids.dtype == offsets.dtype == np.int32 and ids.ndim == 1 and len(ids) == expected_interactions <= 2_000_000 and
          np.all((ids >= 0) & (ids < n)) and offsets.shape == (columns*rows + 1,) and
          offsets[0] == 0 and offsets[-1] == len(ids) and np.all(offsets[1:] >= offsets[:-1]),
          "Unexpected native rendered array or frozen list shape")
    tile_id = np.repeat(np.arange(columns*rows, dtype=np.int32), np.diff(offsets))
    candidates = np.zeros(len(ids), dtype=bool)
    for start in range(0, len(ids), BATCH):
        block = slice(start, start+BATCH)
        ix, ti = ids[block], tile_id[block]
        lo, hi = tile_rectangles(np.stack((ti % columns, ti // columns), axis=1), width, height)
        m, q, o = (value[ix].astype(np.float64) for value in (means, conics.reshape(n, 4), opacity[:, 0]))
        candidates[block] = classify(m, q, o, lo, hi)["tight"]
    witness = data["stable_ids"][ids] == stable
    check(int(witness.sum()) == expected_witness and not np.any(witness & candidates), "A known active witness was omitted")
    chosen = candidates | witness
    entries = np.stack((tile_id[chosen], ids[chosen]), axis=1)
    active_control = witness[chosen]
    survivors = ids[~candidates]
    survivor_counts = np.bincount(tile_id[~candidates], minlength=columns*rows)
    new_offsets = np.concatenate((np.zeros(1, dtype=np.int32), np.cumsum(survivor_counts, dtype=np.int32)))
    check(len(entries) > expected_witness and new_offsets[-1] == len(survivors), "Incomplete sample or survivor list")
    probe_tiles = entries[:, 0]
    lo, hi = tile_rectangles(np.stack((probe_tiles % columns, probe_tiles // columns), axis=1), width, height)
    valid_pixels = (hi-lo+1).prod(axis=1)
    output = dict(omitted_mask_sha256=array_sha(candidates), test_entries_sha256=array_sha(entries),
                  raw_cap_charged_interactions=len(ids), proposal_interactions=int(candidates.sum()),
                  protected_active_witness_interactions=int(witness.sum()), retained_interactions=len(survivors),
                  proposal_pixels=int(valid_pixels[~active_control].sum()),
                  active_control_pixels=int(valid_pixels[active_control].sum()),
                  original_ids_sha256=array_sha(ids), original_offsets_sha256=array_sha(offsets),
                  retained_ids_sha256=array_sha(survivors), retained_offsets_sha256=array_sha(new_offsets))
    return data, entries, active_control, valid_pixels, survivors, new_offsets, output


def checked_resource(mx):
    sample = resource(mx)
    check(mx.get_active_memory() + mx.get_cache_memory() <= LIVE_CACHE_LIMIT, "Probe exceeded live/cache budget")
    return sample


def sealed_preflight():
    path = HERE / PREFLIGHT
    check(digest(path) == PREFLIGHT_SHA, "Proposed omission set differs from the CPU freeze")
    return json.loads(path.read_bytes())["cases"]


def run_capture(mx, alpha_probe, forward, output_dir, name, plan):
    data, entries, controls, stable_pixels, ids, offsets, prepared = plan
    _, (width, height), _, _, _ = CAPTURES[name]
    means, conics, opacities, colors = map(mx.array, (data[key] for key in FIELDS))
    native_entries = mx.array(entries)
    draw_spec = mx.array([width, height, TILE], dtype=mx.uint32)
    probe_spec = mx.array([width, height, TILE, len(entries)], dtype=mx.uint32)
    bg = mx.zeros((3,), dtype=mx.float32)
    before = checked_resource(mx)
    tick = perf_counter()
    maxima, counters = alpha_probe(inputs=[means, conics, opacities, native_entries, probe_spec],
                                  output_shapes=[(len(entries),), (len(entries), 3)],
                                  output_dtypes=[mx.float32, mx.int32], grid=(len(entries), 1, 1),
                                  threadgroup=(128, 1, 1))
    mx.eval(maxima, counters)
    observed_probe_seconds = perf_counter()-tick
    maximum_array, counter_array = np.array(maxima), np.array(counters)
    check(np.array_equal(counter_array[:, 0], stable_pixels) and np.isfinite(maximum_array).all(),
          "Native alpha audit pixel inventory or finite maximum differs")
    below_cutoff = (int(counter_array[~controls, 1].sum()) == 0 and int(counter_array[:, 2].sum()) == 0 and
                    float(maximum_array[~controls].max()) < float(np.float32(1/255)))
    controls_ok = bool(np.array_equal(counter_array[controls, 1], stable_pixels[controls]))
    after_probe = checked_resource(mx)

    def render(members, boundaries):
        layout, edges = mx.array(members), mx.array(boundaries)
        tick = perf_counter()
        result, = forward(inputs=[means, conics, opacities, colors, layout, edges, bg, draw_spec],
                          output_shapes=[(height, width, 3)], output_dtypes=[mx.float32],
                          grid=(height*width, 1, 1), threadgroup=(128, 1, 1))
        mx.eval(result)
        return np.array(result), perf_counter()-tick

    original, first_seconds = render(data["ids"], data["offsets"])
    after_original = checked_resource(mx)
    survivor, second_seconds = render(ids, offsets)
    after_survivor = checked_resource(mx)
    check(np.isfinite(original).all() and np.isfinite(survivor).all(), "Nonfinite native forward output")
    exact_rgb = original.tobytes() == survivor.tobytes()
    archive = output_dir / f"phase372_{name}_alpha_and_frames.npz"
    with archive.open("xb") as stream:
        np.savez(stream, entries=entries, active_controls=controls, maximum_alpha=maximum_array,
                 counts=counter_array, original_frame=original, survivor_frame=survivor)
    return dict(**prepared, source_capture_sha256=CAPTURES[name][0], native_alpha_all_below_cutoff=below_cutoff,
                active_controls_all_reached_cutoff=controls_ok, native_pre_occlusion_audited_pixels=int(counter_array[:, 0].sum()),
                native_proposed_pixels_reaching_cutoff=int(counter_array[~controls, 1].sum()),
                native_max_proposed_alpha=float(maximum_array[~controls].max()),
                exact_native_forward_rgb=exact_rgb, original_frame_sha256=array_sha(original),
                survivor_frame_sha256=array_sha(survivor), output_archive_sha256=digest(archive),
                alpha_probe_dispatch_and_eval_seconds=observed_probe_seconds,
                original_dispatch_eval_and_copy_seconds=first_seconds, survivor_dispatch_eval_and_copy_seconds=second_seconds,
                resource_samples=[before, after_probe, after_original, after_survivor])


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected Phase 372 job")
    wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
    check(wheels == json.loads((DOC / "wheels.json").read_bytes()) and not wheels["missing"], "Unexpected dependencies")
    expected = sealed_preflight()
    import mlx.core as mx
    from mlx_gs.renderer.projected_metal import HEADER, kernels

    mx.set_cache_limit(CACHE)
    try:
        with mx.stream(mx.gpu):
            alpha_probe = mx.fast.metal_kernel(
                "splat_phase372_audit_existing_alpha",
                ["means", "conics", "opacity", "entries", "spec"],
                ["maximum_alpha", "counts"], ALPHA_PROBE, header=HEADER,
            )
            alpha_source_sha = sha256(HEADER.encode()).hexdigest()
            forward, _ = kernels()
            archive = input_report()
            cases = {}
            for name in CAPTURES:
                plan = native_plan(archive, name)
                check(plan[-1] == expected[name], "Native worker proposal differs from the CPU freeze")
                cases[name] = run_capture(mx, alpha_probe, forward, args.out.parent, name, plan)
    finally:
        sleep(4)
    passed = all(all(record[field] for field in ("native_alpha_all_below_cutoff", "active_controls_all_reached_cutoff",
                                                  "exact_native_forward_rgb")) for record in cases.values())
    result = dict(probe_passed=passed, cases=cases, native_alpha_header_sha256=alpha_source_sha,
                  source_image_reads=0, target_pixel_reads=0, dev_reads=0, final_reads=0,
                  optimizer_updates=0, production_planner_invocations=0)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()), result=result,
                               output_checksums={name: entry["output_archive_sha256"] for name,entry in cases.items()}))
    return 0


def summarize(rows, stage):
    result, = indexed(rows, jobs(stage)).values()
    return result["result"]


def main():
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        archive = input_report()
        job_list = jobs(STAGE)
        prepared = {name: native_plan(archive, name)[-1] for name in CAPTURES}
        check(not any(name == "mlx" or name.startswith("mlx.") for name in sys.modules),
              "CPU preflight imported MLX")
        write_report(args.out, dict(status="PASS", jobs=job_list, cases=prepared, target_pixel_reads=0))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Probe requires one complete fresh native worker")
    sealed_preflight()
    sources = (*PROVENANCE, CONTRACT, PREFLIGHT, "phase291_320/audit_phase364_conditioning.py", "phase291_320/wheels.json",
               "run_phase297_replay.py", "run_phase334_kitchen_final.py", "run_phase181_matched_capacity.py")
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, sources)


if __name__ == "__main__":
    sys.exit(main())
