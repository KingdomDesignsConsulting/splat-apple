"""Read captured tile support and compare one geometric exclusion on CPU."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[5]
CAPTURE_SHA = "462eb2457a1ab4c1624fcaa6aaa21d4cdf90be7a1107b5c3e4c05e5b169ede5f"
ROW = 4056
STABLE_ID = 5051
TILE = 16
ALPHA_MIN = 1 / 255
T_MIN = 1e-4


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def coordinates(left, top, width, height):
    y, x = np.mgrid[top:top+height, left:left+width]
    return np.stack([x.ravel(), y.ravel()], axis=1)


def footprint(center, radius, width, height):
    size = np.array([width, height])
    low, high = center-radius, center+radius
    tile_limit = (size+TILE-1)//TILE-1
    start = np.clip(np.floor(low/TILE).astype(np.int64), 0, tile_limit)
    stop = np.clip(np.floor(high/TILE).astype(np.int64), 0, tile_limit)
    half_open = bool((low < size).all() and (high >= 0).all())
    sample_extent = bool((low <= size-1).all() and (high >= 0).all())
    return dict(lower=low.tolist(), upper=high.tolist(), tile_start=start.tolist(), tile_end=stop.tolist(),
                half_open_overlap=half_open, integer_sample_extent_overlap=sample_extent)


def raw_alpha(pixels, centers, conics, opacity):
    delta = pixels[None, :, :]-centers[:, None, :]
    exponent = -.5*np.einsum("rpi,rij,rpj->rp", delta, conics, delta, optimize=True)
    return np.where(exponent > 0, 0, -np.expm1(-np.exp(np.minimum(exponent, 0))*opacity))


def ordered_composite(alpha, colors):
    accepted = np.where(alpha >= ALPHA_MIN, alpha, 0)
    prefix = np.concatenate([np.ones((1, alpha.shape[1])), np.cumprod(1-accepted, axis=0)], axis=0)
    active = (accepted > 0) & (prefix[1:] >= T_MIN)
    weights = prefix[:-1]*np.where(active, accepted, 0)
    return np.einsum("rp,rc->pc", weights, colors), active


def control_cases():
    # Sigma is one pixel on both axes. Its uncapped nominal radius is three pixels.
    settings = (
        ("outside-left-no-tail", -4.0, .8),
        ("outside-right-no-tail", 35.0, .8),
        ("partial-left", -2.0, .8),
        ("partial-right", 33.0, .8),
        ("outside-left-active-tail", -3.1, .95),
        ("right-half-open-only", 34.05, .95),
    )
    rows = {}
    for name, x, opacity in settings:
        center = np.array([x, 7.])
        plan = footprint(center, 3., 32, 16)
        x0, y0 = plan["tile_start"]
        x1, y1 = plan["tile_end"]
        pixels = coordinates(x0*TILE, y0*TILE, (x1-x0+1)*TILE, (y1-y0+1)*TILE)
        alpha = raw_alpha(pixels, center[None, :], np.eye(2)[None, :, :], np.array([[opacity]]))[0]
        rows[name] = dict(**plan, center=center.tolist(), opacity=opacity, nominal_radius=3,
                          maximum_alpha=float(alpha.max()), alpha_qualified_pixels=int((alpha >= ALPHA_MIN).sum()))
    check([row["alpha_qualified_pixels"] for row in rows.values()] == [0, 0, 8, 8, 3, 3],
          "Synthetic overlap controls differ")
    return rows


def witness(capture):
    check(digest(capture) == CAPTURE_SHA, "Archived native capture differs")
    with np.load(capture, allow_pickle=False) as native:
        check(native["stable_ids"][ROW] == STABLE_ID and native["visible"][ROW], "Witness identity differs")
        height, width, _ = native["deterministic_image"].shape
        offsets, ids = native["offsets"], native["ids"]
        tiles = [tile for tile in range(len(offsets)-1) if ROW in ids[offsets[tile]:offsets[tile+1]]]
        check(tiles == [191], "Actual witness membership differs")
        tile = tiles[0]
        columns = (width+TILE-1)//TILE
        left, top = tile%columns*TILE, tile//columns*TILE
        pixels = coordinates(left, top, TILE, TILE)
        members = ids[offsets[tile]:offsets[tile+1]]
        projected = [native[name][members].astype(np.float64) for name in ("means", "conics", "opacities", "colors")]
        alpha = raw_alpha(pixels, *projected[:3])
        rendered, active = ordered_composite(alpha, projected[-1])
        without = members != ROW
        elided, _ = ordered_composite(alpha[without], projected[-1][without])
        index, = np.flatnonzero(members == ROW)
        center = projected[0][index]
        plan = footprint(center, float(native["radii"][ROW]), width, height)
        all_pixels = coordinates(0, 0, width, height)
        whole_image_alpha = raw_alpha(all_pixels, *(field[index:index+1] for field in projected[:3]))
        covariance = native["covariance"][ROW].astype(np.float64)
        largest = np.linalg.eigvalsh((covariance+covariance.T)/2)[-1]
        unbounded_radius = int(np.ceil(3*np.sqrt(largest)))
        observed_rgb = native["deterministic_image"][top:top+TILE, left:left+TILE].reshape(-1, 3)
        reference_error = np.abs(rendered-observed_rgb)
        delta = np.abs(rendered-elided)
        encoded = [(np.clip(frame, 0, 1)*255).astype(np.uint8) for frame in (rendered, elided)]
        changed_bytes = encoded[0] != encoded[1]
        check(reference_error.max() < 1e-5 and int(active[index].sum()) == TILE*TILE and changed_bytes.any(),
              "Expected bounded replay and changed result after dropping witness")
        return dict(
            stable_id=STABLE_ID, image_size=[width, height], camera_depth=float(native["depth"][ROW]),
            center=center.tolist(), capped_radius=float(native["radii"][ROW]),
            uncapped_nominal_radius=unbounded_radius, footprint=plan, assigned_tiles=tiles,
            assigned_tile_interactions=len(members), tile_depth_index=int(index),
            tile_alpha_min=float(alpha[index].min()), tile_alpha_max=float(alpha[index].max()),
            tile_active_after_transmittance=int(active[index].sum()),
            hypothetical_full_image_alpha_qualified_pixels=int((whole_image_alpha >= ALPHA_MIN).sum()),
            full_image_alpha_min=float(whole_image_alpha.min()), full_image_alpha_max=float(whole_image_alpha.max()),
            fp64_native_tile_max_absolute_error=float(reference_error.max()),
            omitted_row_max_absolute_rgb_change=float(delta.max()),
            omitted_row_mean_absolute_rgb_change=float(delta.mean()),
            omitted_row_changed_uint8_channels=int(changed_bytes.sum()),
            omitted_row_changed_uint8_pixels=int(changed_bytes.any(axis=1).sum()),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--capture", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    source_files = ("renderer/projection.py", "renderer/projected_metal.py",
                    "training/bounded_tiles.py", "training/bounded_tiles_keyfix.py")
    result = dict(phase=366, status="VERIFIED", capture_sha256=CAPTURE_SHA,
                  audit_sha256=digest(Path(__file__)),
                  source_sha256={name: digest(ROOT/"mlx_gs"/name) for name in source_files},
                  scope="CPU fixed tile-list replay and synthetic raster overlap; no native invocation",
                  witness=witness(args.capture), controls=control_cases())
    with args.out.open("x") as file:
        json.dump(result, file, indent=2, sort_keys=True)
        file.write("\n")
