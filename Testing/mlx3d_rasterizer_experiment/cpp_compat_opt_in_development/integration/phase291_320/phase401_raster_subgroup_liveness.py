"""Opt-in deterministic tile VJP experiment with subgroup-uniform zero handling."""

import argparse
import ast
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
SOURCES = ("phase291_320/phase401_raster_subgroup_liveness.py",
           "phase291_320/PHASE401_KITCHEN_SUBGROUP_LIVENESS_CONTRACT.md",
           "../../../../mlx_gs/training/deterministic_shape.py",
           "../../../../mlx_gs/renderer/projected_metal.py",
           "../../../../mlx_gs/training/deterministic_shape_keyfix.py")
PINS = {
    "mlx_gs/training/deterministic_shape.py": "0ceb8f9c25150b72c201eaa57bddc5960389433509c4f47c256bec7d6b9cbbba",
    "mlx_gs/renderer/projected_metal.py": "e1ada0a3073a8d2d325986bd8873051e9ba498e4db89dc242eece462a195b706",
    "mlx_gs/training/deterministic_shape_keyfix.py": "f7e5efa839d321cc8c3ae2bad39e034f1a23caf83b8a08a58e3c211920ba6e5d",
}
TILE_INPUTS = ("means", "conics", "opacity", "colors", "ids", "offsets", "cotangent", "factors", "clamped", "spec")
FLAGS_INPUTS = ("means", "conics", "opacity", "ids", "offsets", "spec")
DEAD_FLOOR = .20
ATTRIBUTION_MARGIN_MS = 1.0
ATTRIBUTION_STEP_FRACTION = .10
BASELINE_REDUCTION = """        for (uint k=0;k<17;++k) {
            float sum=simd_sum(values[k]);
            if (simd_lane==0) subtotals[simd_id][k]=sum;
        }
"""
LIVE_REDUCTION = """        bool group_live=simd_any(contributes);
        if (group_live) {
            for (uint k=0;k<17;++k) {
                float sum=simd_sum(values[k]);
                if (simd_lane==0) subtotals[simd_id][k]=sum;
            }
        } else if (simd_lane==0) {
            for (uint k=0;k<17;++k) subtotals[simd_id][k]=0.0f;
        }
"""
FLAGS_LOOP = """    for (int j=stop-1;j>=start;--j) {
        bool contributes=in_image && j<end && alpha_for(ids[j],pixel,means,conics,opacity)>=1.0f/255.0f;
        bool group_live=simd_any(contributes);
        if (simd_lane==0) group_flags[8*j+simd_id]=ushort(group_live);
    }
"""


def require(valid, message):
    if not valid:
        raise ValueError(message)


def source_hash(raw):
    return sha256(raw).hexdigest()


def literal_source(raw, name):
    tree = ast.parse(raw)
    value, = (node.value for node in tree.body if isinstance(node, ast.Assign) and
              any(isinstance(target, ast.Name) and target.id == name for target in node.targets))
    return ast.literal_eval(value)


def replace_once(text, before, after):
    require(text.count(before) == 1, "Pinned Metal source insertion point differs")
    return text.replace(before, after, 1)


def shader_sources():
    raw = {name: (ROOT / name).read_bytes() for name in PINS}
    require({name: source_hash(value) for name, value in raw.items()} == PINS, "Frozen raster source differs")
    shape = raw["mlx_gs/training/deterministic_shape.py"]
    alpha = literal_source(raw["mlx_gs/renderer/projected_metal.py"], "HEADER")
    factors = literal_source(shape, "_FACTOR_HEADER")
    original = literal_source(shape, "_TILE_SOURCE")
    candidate = replace_once(original, "        float values[17]={};\n", "        float values[17]={};\n        bool contributes=false;\n")
    candidate = replace_once(candidate, "            if (alpha>=1.0f/255.0f) {\n",
                         "            if (alpha>=1.0f/255.0f) {\n                contributes=true;\n")
    candidate = replace_once(candidate, BASELINE_REDUCTION, LIVE_REDUCTION)
    post = "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    require(original.count(post) == candidate.count(post) == 2 and
            candidate[candidate.index(post):] == original[original.index(post):] and
            candidate[candidate.index("        bool group_live="):candidate.index(post)] == LIVE_REDUCTION,
            "Subgroup branch crossed a threadgroup barrier or changed the ordered combine")

    prefix, _ = original.split("    // All lanes traverse", 1)
    prefix = replace_once(prefix, "    threadgroup float subtotals[8][17];\n", "")
    prefix = replace_once(prefix, "    float3 upstream=float3(0.0f);\n    float3 suffix=float3(0.0f);\n", "")
    prefix = replace_once(prefix, "        uint p=y*w+x;\n        upstream=float3(cotangent[3*p],cotangent[3*p+1],cotangent[3*p+2]);\n", "")
    require("threadgroup_barrier" not in prefix and "float transmittance=1.0f;" in prefix,
            "Liveness diagnostic went outside frozen alpha/replay ownership")
    return original, candidate, prefix + FLAGS_LOOP, alpha, factors


@lru_cache(maxsize=1)
def _tile_kernel():
    import mlx.core as mx

    _, source, _, alpha, factors = shader_sources()
    return mx.fast.metal_kernel("splat_phase401_subgroup_liveness_tiles", list(TILE_INPUTS),
                                ["partials"], source, header=alpha + factors)


def candidate_kernels(original_kernels):
    """Build once under lease before any timed trial, leaving factors/reducer unchanged."""
    from phase140_gpu_lease import require_inherited_lease

    require_inherited_lease()
    factor, _, reducer = original_kernels
    return factor, _tile_kernel(), reducer


@lru_cache(maxsize=1)
def _flag_kernel():
    import mlx.core as mx

    _, _, source, alpha, _ = shader_sources()
    return mx.fast.metal_kernel("splat_phase401_subgroup_liveness_evidence", list(FLAGS_INPUTS),
                                ["group_flags"], source, header=alpha)


def liveness(mx, means, conics, opacity, ids, offsets, spec, out=None):
    """Separate diagnostic with one family-owned flag per original slot and SIMD group."""
    from phase140_gpu_lease import require_inherited_lease
    import numpy as np

    require_inherited_lease()
    total = ids.size
    require(ids.ndim == offsets.ndim == 1 and ids.dtype == offsets.dtype == mx.int32 and
            spec.shape == (3,) and spec.dtype == mx.uint32 and 0 < total <= 2_000_000,
            "Liveness witness exceeded the original slot budget or list layout")
    width, height, tile = np.asarray(spec).tolist()
    bounds, original_ids = np.asarray(offsets), np.asarray(ids)
    require(0 < width <= 1024 and 0 < height <= 1024 and tile == 16 and
            bounds.size == ((width + 15)//16)*((height + 15)//16) + 1 and
            bounds[0] == 0 and bounds[-1] == total and np.all(bounds[1:] >= bounds[:-1]) and
            np.min(original_ids) >= 0 and np.max(original_ids) < means.shape[0],
            "Liveness witness did not receive the real bounded tile plan")
    flags, = _flag_kernel()(inputs=[means, conics, opacity, ids, offsets, spec], output_shapes=[(total, 8)],
                             output_dtypes=[mx.uint16], grid=((offsets.size - 1) * 256, 1, 1), threadgroup=(256, 1, 1))
    mx.eval(flags)
    native = np.asarray(flags)
    require(native.dtype == np.uint16 and native.shape == (total, 8) and np.max(native) <= 1,
            "Native group liveness flags differ from their exact domain")
    if out is not None:
        with Path(out).open("xb") as stream:
            np.save(stream, native, allow_pickle=False)
    dead = native.size - int(np.count_nonzero(native))
    return dict(original_slots=total, groups=native.size, dead_groups=dead, dead_fraction=dead/native.size, dead_floor=DEAD_FLOOR,
                opportunity_gate=5*dead >= native.size, flags_sha256=source_hash(native.tobytes()))


def attribution_rows(cases, rankings):
    require([row["case"] for row in cases] == ["active", "ordinary"] and [row["case"] for row in rankings] ==
            ["active", "ordinary"], "Expected both Kitchen attribution cases")
    others = ("backward_factors", "backward_key_sort", "backward_row_reduce")
    results = []
    for case, rank in zip(cases, rankings, strict=True):
        stages = case["diagnostic_stages"]
        names = (*others, "backward_clamped_vjp") if "backward_clamped_vjp" in stages else others
        runner = max(stages[name]["median_ms"] for name in names)
        tile = stages["backward_tiles"]["median_ms"]
        total = case["full_step"]["median_ms"]
        require(all(math.isfinite(x) and x > 0 for x in (runner, tile, total)), "Invalid backward attribution")
        exact = case["exact_phase383"] and case["detached_loss_cotangent_exact"]
        passed = (exact and rank["leading_substage"] == "backward_tiles" and rank["routing_eligible"] and
                  tile - runner >= ATTRIBUTION_MARGIN_MS and tile >= ATTRIBUTION_STEP_FRACTION*total)
        results.append(dict(case=case["case"], exact=exact, tile_ms=tile, next_substage_ms=runner,
                            tile_to_complete_step=tile/total, attribution_gate=passed))
    return results


def require_attribution(report_sha256):
    """Authenticate a Phase 399 native receipt before candidate measurement."""
    from phase388_cold_restart import archived_supervisor, authenticated_workers
    from qualification_common import HERE, digest

    report, directory = archived_supervisor("PHASE401_P399_REPORT", report_sha256, "399", 1)
    worker, = authenticated_workers(report, directory, lambda job: job["workload"] == "deterministic-backward-profile")
    observed = report["matrix"]
    require(observed == worker["result"]["result"] and observed["scene"] == "kitchen" and observed["exact_gate"] and
            observed["next_focus"] == "backward_tiles" and
            all(digest(HERE / name) == expected for name, expected in report["manifest"]["scripts"].items()),
            "Phase 399 source, Kitchen attribution or exactness differs")
    rows = attribution_rows(observed["cases"], observed["rankings"])
    require(all(row["attribution_gate"] for row in rows), "Tile partials did not materially lead both Kitchen states")
    return dict(report_sha256=report_sha256, worker_sha256=worker["checkpoint"]["report_sha"], rows=rows)


def cpu_preflight():
    import numpy as np

    original, candidate, flags, alpha, factors = shader_sources()
    cutoff = np.float32(1)/np.float32(255)
    below = np.nextafter(cutoff, -np.inf, dtype=np.float32)
    activity = np.full((5, 256), below, dtype=np.float32)
    inside = np.ones((5, 256), dtype=bool)
    end = np.full((5, 256), 4, dtype=np.int32)
    activity[1, ::32] = cutoff
    activity[2, ::32] = cutoff
    inside[2, 64:] = False
    activity[3] = cutoff
    end[3] = 3
    activity[4, 127] = cutoff
    eligible = inside & (3 < end) & (activity >= cutoff)
    groups = eligible.reshape(5, 8, 32).any(axis=-1)
    require(groups.sum(axis=1).tolist() == [0, 8, 2, 0, 1], "CPU subgroup guard/cutoff boundary differs")
    field_values = np.where(eligible[:, :, None], np.arange(17, dtype=np.float32) - 8, np.float32(0))
    untouched = field_values.reshape(5, 8, 32, 17).sum(axis=2, dtype=np.float32)
    gated = np.where(groups[:, :, None], untouched, np.float32(0))
    require(gated.tobytes() == untouched.tobytes(), "CPU dead-group zero ownership differs")
    return dict(status="PASS", phase=401, original_tile_sha256=source_hash(original.encode()),
                candidate_tile_sha256=source_hash(candidate.encode()), liveness_shader_sha256=source_hash(flags.encode()),
                exact_header_sha256=source_hash((alpha + factors).encode()), live_group_counts=groups.sum(axis=1).tolist(),
                guarded_sync_barriers=2, native_execution=False, source_pins=PINS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("x") as stream:
        json.dump(cpu_preflight(), stream, sort_keys=True, indent=2)
        stream.write("\n")
