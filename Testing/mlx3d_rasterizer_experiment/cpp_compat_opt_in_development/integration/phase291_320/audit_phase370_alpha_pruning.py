"""CPU feasibility of conservative below-cutoff exclusions within existing tile lists."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

import audit_phase364_conditioning as census


READBACK = "a4b1bff25e717903b3a8b43c113b691d46ef574624b400966340749be461a251"
METHOD = "e642b0f07ea929e3a04939a1c161c1c82c5ddff80766cc68a089aee4a9542480"
U = 2**-24
GAMMA = 12*U/(1-12*U)
UNDERFLOW_PAD = 2**-36
MAGNITUDE_LIMIT = 2**30
TAU = float(np.float32(1/255))
HALF_LIMIT = -np.log1p(-TAU/2)
FULL_LIMIT = -np.log1p(-TAU)
TILE = 16
BATCH = 4096


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def tile_rectangles(tiles, width, height):
    lo = tiles*TILE
    hi = np.minimum(lo+TILE-1, [width-1, height-1])
    return lo, hi


def tangent_lower(x, y, a, h, c, low, high):
    q = a*x*x + 2*h*x*y + c*y*y
    gx, gy = 2*(a*x+h*y), 2*(h*x+c*y)
    x0 = np.where(gx >= 0, low[:, 0], high[:, 0])
    y0 = np.where(gy >= 0, low[:, 1], high[:, 1])
    return q + gx*(x0-x) + gy*(y0-y)


def conservative_lower(centers, conics, alpha, lo, hi):
    """Two real-valued lower bounds with a provisional binary32 polynomial guard."""
    low, high = lo-centers, hi-centers
    a, b1, b2, c = conics.T
    h = (b1+b2)*.5
    det = a*c-h*h
    limit = np.max(np.maximum(np.abs(low), np.abs(high)), axis=1)
    safe = ((a > 0) & (c > 0) & (det > (a*c+h*h)*2**-45)
            & (np.max(np.abs(conics), axis=1) <= MAGNITUDE_LIMIT)
            & (limit <= MAGNITUDE_LIMIT)
            & (0 <= alpha) & (alpha <= 1)
            & np.isfinite(conics).all(axis=1) & np.isfinite(limit))
    cheap = np.full(len(a), -np.inf)
    tight = np.full(len(a), -np.inf)
    if not np.any(safe):
        return cheap, tight, safe
    a, b1, b2, c, h, det, low, high = (value[safe] for value in (a, b1, b2, c, h, det, low, high))
    distance = np.maximum(0, np.maximum(low, -high))
    cheap[safe] = np.maximum(det/c*distance[:, 0]**2, det/a*distance[:, 1]**2)
    tight[safe] = cheap[safe]
    for x in (low[:, 0], high[:, 0]):
        y = np.clip(-h*x/c, low[:, 1], high[:, 1])
        tight[safe] = np.maximum(tight[safe], tangent_lower(x, y, a, h, c, low, high))
    for y in (low[:, 1], high[:, 1]):
        x = np.clip(-h*y/a, low[:, 0], high[:, 0])
        tight[safe] = np.maximum(tight[safe], tangent_lower(x, y, a, h, c, low, high))
    xabs, yabs = np.maximum(np.abs(low), np.abs(high)).T
    absolute_terms = a*xabs*xabs + (np.abs(b1)+np.abs(b2))*xabs*yabs + c*yabs*yabs
    error = GAMMA*absolute_terms + UNDERFLOW_PAD
    cheap[safe] = np.maximum(0, cheap[safe]-error)
    tight[safe] = np.maximum(0, tight[safe]-error)
    return cheap, tight, safe


def eligible(lower, opacity, safe, limit):
    # Compare in log space, with the limit moved toward zero for FP64 safety.
    q_cutoff = 2*np.log(np.maximum(opacity, np.finfo(np.float64).tiny)/np.nextafter(limit, 0))
    return safe & (lower > q_cutoff)


def raster_max(centers, conics, opacity, lo, hi):
    """Exhaust actual in-image integer lanes with independent FP64 and FP32 alpha."""
    offset_y, offset_x = (grid.ravel() for grid in np.indices((TILE, TILE)))
    x = lo[:, 0, None]+offset_x
    y = lo[:, 1, None]+offset_y
    actual = (x <= hi[:, 0, None]) & (y <= hi[:, 1, None])
    maxima = []
    for dtype in (np.float32, np.float64):
        dx = x.astype(dtype)-centers[:, 0, None].astype(dtype)
        dy = y.astype(dtype)-centers[:, 1, None].astype(dtype)
        a, b1, b2, c = conics.astype(dtype).T[:, :, None]
        power = dtype(-.5)*(a*dx*dx+(b1+b2)*dx*dy+c*dy*dy)
        attenuation = np.exp(np.minimum(power, 0))*opacity[:, None].astype(dtype)
        alpha = (dtype(1)-np.exp(-attenuation)) if dtype == np.float32 else -np.expm1(-attenuation)
        maxima.append(np.max(np.where(actual & (power <= 0), alpha, 0), axis=1))
    return np.maximum(*maxima)


def classify(centers, conics, opacity, lo, hi):
    cheap, tight, safe = conservative_lower(centers, conics, opacity, lo, hi)
    return dict(cheap=eligible(cheap, opacity, safe, HALF_LIMIT),
                tight=eligible(tight, opacity, safe, HALF_LIMIT),
                tight_without_exp_margin=eligible(tight, opacity, safe, FULL_LIMIT),
                safe=safe)


def controls():
    cutoff_opacity = float(np.float32(-np.log1p(-TAU)))
    near_rank_one = -float(np.nextafter(np.float32(1), 0, dtype=np.float32))
    samples = (
        ("empty_left_edge", [-4., 7.], [1., 0., 0., 1.], .8, [0, 0], [32, 16], True),
        ("empty_right_edge", [35., 7.], [1., 0., 0., 1.], .8, [1, 0], [32, 16], True),
        ("three_sigma_bright_tail", [-3.1, 7.], [1., 0., 0., 1.], .95, [0, 0], [32, 16], False),
        ("partial_right_tile", [22., 16.], [1., 0., 0., 1.], .8, [1, 1], [18, 17], True),
        ("near_singular_diagonal_tail", [-4096., -4096.], [1., near_rank_one, near_rank_one, 1.],
         .9, [0, 0], [16, 16], False),
        ("alpha_cutoff_tie", [0., 0.], [1., 0., 0., 1.], cutoff_opacity, [0, 0], [16, 16], False),
        ("below_full_limit_inside_margin", [0., 0.], [1., 0., 0., 1.],
         float(np.float32(.75*cutoff_opacity)), [0, 0], [16, 16], False),
        ("low_opacity", [0., 0.], [1., 0., 0., 1.], .0005, [0, 0], [16, 16], True),
        ("indefinite_refusal", [50., 50.], [1., 1.01, 1.01, 1.], .9, [0, 0], [16, 16], False),
    )
    result = {}
    for name, center, q, opacity, tile, dimensions, expected in samples:
        center, q, opacity = (np.asarray([value], dtype=np.float32).astype(np.float64)
                              for value in (center, q, opacity))
        lo, hi = tile_rectangles(np.array([tile]), *dimensions)
        decisions = classify(center, q, opacity, lo, hi)
        maximum = float(raster_max(center, q, opacity, lo, hi)[0])
        decision = bool(decisions["tight"][0])
        census.require(decision == expected and (not decision or maximum < TAU), "Unexpected control: "+name)
        if name in {"three_sigma_bright_tail", "near_singular_diagonal_tail"}:
            census.require(maximum >= TAU, "Expected active tail: "+name)
        if name == "below_full_limit_inside_margin":
            census.require(decisions["tight_without_exp_margin"][0], "Cutoff margin control differs")
        result[name] = dict(pixel_lo=lo[0].tolist(), pixel_hi=hi[0].tolist(),
                            maximum_emulated_alpha=maximum,
                            **{key: bool(value[0]) for key,value in decisions.items()})
    return result


def replay_sampled_visits(centers, conics, opacity, depths, first, last, width, height):
    """Approximate reachable alpha calls after ordering and early transmittance stops."""
    columns, rows = (width+TILE-1)//TILE, (height+TILE-1)//TILE
    integral = (depths-depths.min())/(depths.max()-depths.min()+np.float32(1e-6))
    bins = np.minimum((integral*np.float32(0xffffffff)).astype(np.uint64), np.uint64(0xffffffff))
    sample = np.rint(np.linspace(0, columns*rows-1, 48)).astype(np.int64)
    visited, prunable, all_visits = 0, 0, 0
    for index in sample:
        tile = np.array([[index % columns, index // columns]])
        active = (depths > census.LOW) & (first <= tile).all(axis=1) & (last >= tile).all(axis=1)
        members = np.flatnonzero(active)
        if not len(members):
            continue
        members = members[np.argsort(bins[members], kind="stable")]
        lo, hi = (value[0] for value in tile_rectangles(tile, width, height))
        y, x = (grid.ravel().astype(np.float32) for grid in np.mgrid[lo[1]:hi[1]+1, lo[0]:hi[0]+1])
        pos, q, o = (value[members] for value in (centers, conics, opacity))
        dx, dy = x[None, :]-pos[:, 0, None], y[None, :]-pos[:, 1, None]
        a, b1, b2, c = q.T[:, :, None]
        power = np.float32(-.5)*(a*dx*dx+(b1+b2)*dx*dy+c*dy*dy)
        alpha = np.float32(1)-np.exp(-np.exp(np.minimum(power, 0))*o[:, None])
        alpha = np.where((power <= 0) & (alpha >= np.float32(TAU)), alpha, np.float32(0))
        prefix = np.concatenate([np.ones((1, x.size), dtype=np.float32),
                                 np.cumprod(np.float32(1)-alpha, axis=0)], axis=0)
        reached = prefix[:-1] >= np.float32(1e-4)
        mask = classify(*(value.astype(np.float64) for value in (pos, q, o)), lo[None, :], hi[None, :])["tight"]
        census.require(not np.any(alpha[mask]), "Replay found an admitted pruned lane")
        all_visits += reached.size
        visited += int(reached.sum())
        prunable += int(reached[mask].sum())
    return dict(sample_tiles=len(sample), all_candidate_pixels=all_visits, reachable_alpha_calls=visited,
                proposed_skipped_reachable_calls=prunable, proposed_skipped_fraction=prunable/visited)


def scene(name, paths, proof):
    spec = census.SCENES[name]
    geometry, arrays, _, manifest, _, _ = census.authenticate(spec, *paths)
    chosen = proof["scenes"][name]["selected_real_validation_case"]
    index = chosen["view_index"]
    stable_id = chosen["gaussian_id"]
    means, scales, quats, opacity = (arrays["parameter_"+key] for key in
                                     ("means", "scales", "quaternions", "opacities"))
    factor = census.world_factor(scales, quats)
    homogeneous = np.column_stack((means, np.ones(len(means), dtype=np.float32)))
    z, center, cov = census.projection(homogeneous, geometry["W2C"][index], geometry["intrinsics"][index],
                                       factor @ factor.swapaxes(1, 2), stable=False)
    trace, determinant, _ = census.metrics(cov)
    mid = trace*np.float32(.5)
    radii = np.ceil(np.float32(3)*np.sqrt(np.maximum(np.float32(1e-10),
                    mid+np.sqrt(np.maximum(np.float32(1e-10), mid*mid-determinant))))).clip(0, 1000)
    a, b, c, d = cov.reshape(-1, 4).T
    conics = np.stack((d, -b, -c, a), axis=1)/np.maximum(determinant, census.FLOOR)[:, None]
    opacity = np.float32(1)/(np.float32(1)+np.exp(-opacity[:, 0]))
    width, height = spec["size"]
    first, last = census.tile_boxes(center, radii, width, height)
    span = last-first+1
    counts = span.prod(axis=1)*(z > census.LOW)
    raw_count = int(counts.sum())
    census.require(raw_count == chosen["view_total_planner_interactions"] and 0 < raw_count <= 2_000_000 and
                   manifest["views"][index]["role"] == "train", "Unexpected full planner inventory")
    starts = np.cumsum(counts)-counts
    row = np.repeat(np.arange(len(counts)), counts)
    offset = np.arange(raw_count)-starts[row]
    tiles = first[row]+np.stack((offset % span[row, 0], offset // span[row, 0]), axis=1)
    tally = dict(cheap=0, tight=0, tight_without_exp_margin=0, safe=0)
    examined_pixels, potential_pixels, proposed_skipped_pixels = 0, 0, 0
    witness_members, witness_pruned = 0, 0
    maximum_pruned_alpha = 0.
    for start in range(0, raw_count, BATCH):
        block = slice(start, start+BATCH)
        ii = row[block]
        lo, hi = tile_rectangles(tiles[block], width, height)
        m, q, o = (values[ii].astype(np.float64) for values in (center, conics, opacity))
        decisions = classify(m, q, o, lo, hi)
        census.require(np.all(~decisions["cheap"] | decisions["tight"]), "Cheap decision outpaces the tight bound")
        pixels = (hi-lo+1).prod(axis=1)
        potential_pixels += int(pixels.sum())
        for key, value in decisions.items():
            tally[key] += int(value.sum())
        pruning = decisions["tight"]
        proposed_skipped_pixels += int(pixels[pruning].sum())
        witness = arrays["ids"][ii] == stable_id
        witness_members += int(witness.sum())
        witness_pruned += int((witness & pruning).sum())
        if np.any(pruning):
            observed = raster_max(*(value[pruning] for value in (m, q, o, lo, hi)))
            census.require(np.all(observed < TAU), "CPU emulation found an alpha-qualified discarded interaction")
            maximum_pruned_alpha = max(maximum_pruned_alpha, float(observed.max()))
            examined_pixels += int(pixels[pruning].sum())
    census.require(examined_pixels == proposed_skipped_pixels and witness_members > witness_pruned and
                   not any(name == "mlx" or name.startswith("mlx.") for name in sys.modules),
                   "Pruning coverage differs or native libraries loaded")
    return dict(view_index=index, descriptor_sha256=spec["descriptor"], checkpoint_sha256=spec["checkpoint"],
                population=len(counts), image_size=spec["size"], raw_cap_charged_interactions=raw_count,
                **tally, raw_tight_pruned_fraction=tally["tight"]/raw_count,
                theoretical_pixel_visits=potential_pixels, skipped_pixel_upper_bound=proposed_skipped_pixels,
                checked_proposed_pixel_visits=examined_pixels, max_emulated_alpha_in_proposed_drops=maximum_pruned_alpha,
                tracked_witness_stable_id=stable_id, tracked_witness_tile_entries=witness_members,
                tracked_witness_tile_entries_proposed_skipped=witness_pruned,
                sampled_transmittance_replay=replay_sampled_visits(center, conics, opacity, z,
                                                                  first, last, width, height))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    keys = ("descriptor", "storage", "checkpoint", "protocol")
    for name in census.SCENES:
        for key in keys:
            parser.add_argument(f"--{name}-{key}", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    readback = Path(census.__file__).with_name("phase364_conditioning_readback.json")
    census.require(digest(readback) == READBACK and digest(Path(census.__file__)) == METHOD,
                   "Phase 364 source or witness selection differs")
    proof = json.loads(readback.read_bytes())
    result = dict(phase=370, status="FEASIBILITY_ONLY", phase364_sha256=READBACK,
                  audit_source_sha256=digest(Path(__file__)), gpu_invocations=0, source_or_target_image_reads=0,
                  polynomial_margin_gamma=GAMMA, polynomial_underflow_pad=UNDERFLOW_PAD,
                  magnitude_limit=MAGNITUDE_LIMIT, fp32_alpha_threshold=TAU,
                  ideal_alpha_budget=TAU/2, controls=controls(),
                  endpoints={name: scene(name, [getattr(args, name+"_"+key) for key in keys], proof)
                             for name in census.SCENES})
    with args.out.open("x") as file:
        json.dump(result, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
