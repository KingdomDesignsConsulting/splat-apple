"""Measure a cheap binary32 omission guard against existing exact native alpha evidence."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import audit_phase370_alpha_pruning as feasibility


PHASE_368 = "56bf2861fde5862a2bc2ec8d7eb1166ad5d4f278e06b7dd9c539ffc9959f783c"
PHASE_372 = "08c4105b4e422370ecdbb081aa41cd184c4b8923104375bafd462c6b8b180259"
STUDY_370 = "24af3de5b44a104e24c62bffa455cdc8474e845a4e406b6e502dee820edb7483"
UP, DOWN = map(np.float32, (1+2**-20, 1-2**-20))
ERROR_MULTIPLIER = np.float32(2**-18)
Q_UNDERFLOW_PAD = np.float32(2**-32)
FACTOR_PAD = np.float32(2**-64)
OFFSET_PAD = np.float32(2**-48)
MIN_DIAGONAL = np.float32(2**-30)
MAX_MAGNITUDE = np.float32(2**30)
# Each threshold is rounded upward from the safe log-space bound at its tier's maximum opacity.
LEVELS = np.array([12.5, 11.125, 9.75, 8.375, 7., 5.625, 4.25, 2.875, 1.5, 0.], dtype=np.float32)
OPACITY_LIMITS = np.exp2(-np.arange(len(LEVELS), dtype=np.float32))
SIZES = {"kitchen": (640, 480), "room": (384, 256)}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def tensor_digest(array):
    return sha256(array.tobytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def row_factors(conics, opacity):
    a, b1, b2, c = conics.T.astype(np.float32)
    opacity = opacity.astype(np.float32)
    valid = ((a >= MIN_DIAGONAL) & (c >= MIN_DIAGONAL) &
             (np.max(np.abs(conics), axis=1) <= MAX_MAGNITUDE) & np.isfinite(conics).all(axis=1) &
             (opacity >= 0) & (opacity <= 1))
    safe_a = np.where(valid, a, np.float32(1))
    safe_c = np.where(valid, c, np.float32(1))
    cross_upper = (np.abs(b1)+np.abs(b2))*UP + FACTOR_PAD
    h_upper = np.float32(.5)*cross_upper
    hx = (h_upper*h_upper/safe_c)*UP + FACTOR_PAD
    hy = (h_upper*h_upper/safe_a)*UP + FACTOR_PAD
    kx, ky = (a-hx)*DOWN, (c-hy)*DOWN
    levels = np.sum(opacity[:, None] <= OPACITY_LIMITS, axis=1)-1
    cutoff = LEVELS[np.maximum(levels, 0)]
    return a, c, cross_upper, kx, ky, cutoff, valid & (kx > 0) & (ky > 0)


def omit_interactions(centers, lo, hi, factors):
    a, c, cross_upper, kx, ky, cutoff, valid = factors
    lower = lo.astype(np.float32)-centers.astype(np.float32)
    upper = hi.astype(np.float32)-centers.astype(np.float32)
    magnitudes = np.maximum(np.abs(lower), np.abs(upper))
    valid = valid & np.isfinite(magnitudes).all(axis=1) & (magnitudes <= MAX_MAGNITUDE).all(axis=1)
    dx, dy = np.maximum(0, np.maximum(lower, -upper)*DOWN-OFFSET_PAD).T
    x, y = (magnitudes*UP+OFFSET_PAD).T
    q_lower = np.maximum(kx*dx*dx, ky*dy*dy)*DOWN
    max_abs_terms = (a*x*x+cross_upper*x*y+c*y*y)*UP
    error = max_abs_terms*ERROR_MULTIPLIER+Q_UNDERFLOW_PAD
    return valid & ((cutoff == 0) | (q_lower > (cutoff+error)*UP))


def classifications(centers, conics, opacity, lo, hi):
    return {"tight": omit_interactions(centers, lo, hi, row_factors(conics, opacity))}


def scene(name, source_report, omission_report):
    orig_dir = source_report.with_name(source_report.stem+"_artifacts")
    observed_dir = omission_report.with_name(omission_report.stem+"_artifacts")
    archive = orig_dir / f"phase368_{name}_native.npz"
    observed = observed_dir / f"phase372_{name}_alpha_and_frames.npz"
    native = json.loads(omission_report.read_bytes())["matrix"]["cases"][name]
    check(digest(observed) == native["output_archive_sha256"] and digest(archive) == native["source_capture_sha256"]
          and native["native_alpha_all_below_cutoff"] and native["exact_native_forward_rgb"], "Frozen native evidence differs")
    width, height = SIZES[name]
    columns = (width+15)//16
    with np.load(archive, allow_pickle=False) as capture, np.load(observed, allow_pickle=False) as evidence:
        ids, offsets = capture["ids"], capture["offsets"]
        tile_ids = np.repeat(np.arange(len(offsets)-1, dtype=np.int32), np.diff(offsets))
        centers, conics, opacity, depths = (capture[key] for key in ("means", "conics", "opacities", "depths"))
        conics = conics.reshape(-1, 4)
        opacity = opacity[:, 0]
        factors = row_factors(conics, opacity)
        omitted = np.zeros(len(ids), dtype=bool)
        left_top = np.full((len(centers), 2), [columns, (height+15)//16], dtype=np.int32)
        right_bottom = np.full((len(centers), 2), -1, dtype=np.int32)
        all_tiles = np.stack((tile_ids % columns, tile_ids // columns), axis=1)
        for axis in (0, 1):
            np.minimum.at(left_top[:, axis], ids, all_tiles[:, axis])
            np.maximum.at(right_bottom[:, axis], ids, all_tiles[:, axis])
        check(np.array_equal(np.prod(right_bottom-left_top+1, axis=1) *
                             (right_bottom[:, 0] >= 0), np.bincount(ids, minlength=len(centers))),
              "Archived per-row tile rectangle differs")
        for start in range(0, len(ids), feasibility.BATCH):
            b = slice(start, start+feasibility.BATCH)
            rows = ids[b]
            low, high = feasibility.tile_rectangles(all_tiles[b], width, height)
            omitted[b] = omit_interactions(centers[rows], low, high, tuple(value[rows] for value in factors))
        entries = evidence["entries"]
        key = (entries[:, 0].astype(np.int64)<<32)|entries[:, 1]
        raw_key = (tile_ids.astype(np.int64)<<32)|ids
        known_mask = np.isin(raw_key, key[~evidence["active_controls"]])
        check(not np.any(omitted & ~known_mask), "Cheap guard nominated a lane outside the native below-cutoff receipt")
        audited_key = np.isin(key, raw_key[omitted])
        maxima = evidence["maximum_alpha"][audited_key]
        check(len(maxima) == int(omitted.sum()) and maxima.size > 0 and
              np.max(maxima) < feasibility.TAU and np.all(evidence["counts"][audited_key, 1:] == 0),
              "Cheap proposal lacks existing native pixel evidence")
        with patch.object(feasibility, "classify", classifications):
            sampled = feasibility.replay_sampled_visits(centers, conics, opacity, depths,
                                                        left_top, right_bottom, width, height)
        return dict(
            original_interactions=len(ids), proposed_f32_omissions=int(omitted.sum()),
            proposed_f32_omission_fraction=float(omitted.mean()), proposed_omission_mask_sha256=tensor_digest(omitted),
            all_proposals_covered_by_phase372=True, maximum_archived_native_alpha=float(maxima.max()),
            native_pixels_already_verified=int(evidence["counts"][audited_key, 0].sum()),
            rows_with_defensible_conic_factors=int(factors[-1].sum()), sampled_transmittance=sampled,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase368", required=True, type=Path)
    cli.add_argument("--phase372", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    check(digest(args.phase368) == PHASE_368 and digest(args.phase372) == PHASE_372 and
          digest(Path(feasibility.__file__)) == STUDY_370, "Historical input differs")
    ideal_alpha = -np.expm1(-(OPACITY_LIMITS.astype(np.float64)*np.exp(-LEVELS.astype(np.float64)/2)))
    check(np.all(ideal_alpha < feasibility.TAU/2), "Tier does not preserve half-cutoff headroom")
    result = dict(phase=373, status="FEASIBILITY_ONLY", audit_sha256=digest(Path(__file__)),
                  phase368_sha256=PHASE_368, phase372_sha256=PHASE_372, gpu_invocations=0, new_pixel_source_reads=0,
                  binary32_opacity_tier_bounds=[[float(o), float(q), float(a)]
                                              for o,q,a in zip(OPACITY_LIMITS, LEVELS, ideal_alpha, strict=True)],
                  cases={name: scene(name, args.phase368, args.phase372) for name in SIZES})
    with args.out.open("x") as file:
        json.dump(result, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
