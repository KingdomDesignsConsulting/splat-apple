"""Private fixed-width SSIM forward filter over the installed subgroup trainer."""

import argparse
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path
import sys
from unittest.mock import patch

from mlx_gs import prepared_train_subgroup_tiles as subgroup

PAYLOAD_SHA256 = "972f57701afb2e9a47cb2f046f8919e65213ad8f588f576f2583de4c8ad3039f"
SHADERS = {
    "480x640-horizontal": "98e83de3db55b0163dbfb46a4085821e106ab560bee688ae2601efab2f0671a8",
    "480x640-vertical": "59a5bfa8e96fa256a6fa8b3fc7a09ca9abcd52bca1d90743cff4aecf1316ef4f",
    "256x384-horizontal": "e44b69c2c0e8f9200c56c463ad51b71bf12dfeff7da7c60cead33fe2fdf0396e",
    "256x384-vertical": "c404f07023976d2c806fd50ef992b2e95938f2d91923fff200e1f5bc66749559",
}


def verified_filter():
    source = files("mlx_gs.training").joinpath("fixed_filter_experimental.py").read_bytes()
    if sha256(source).hexdigest() != PAYLOAD_SHA256:
        raise ValueError("Installed fixed filter payload differs")
    from mlx_gs.training import fixed_filter_experimental as payload

    generated = {f"{h}x{w}-{axis}": sha256(payload.shader((n, h, w, c), axis).encode()).hexdigest()
                 for n, h, w, c in payload.SHAPES for axis in payload.AXES}
    if generated != SHADERS:
        raise ValueError("Installed fixed filter shader differs")
    return payload


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if any(flag in args for flag in ("-h", "--help")):
        return subgroup.main(args)
    validate = "--validate-only" in args
    try:
        if not validate:
            subgroup.compact.inherited_lease()
        payload = verified_filter()
        from mlx_gs import preview_checkpoint as preview

        cli = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        cli.add_argument("--descriptor", type=Path, required=True)
        cli.add_argument("--descriptor-sha256", required=True)
        flags, _ = cli.parse_known_args(args)
        raw = preview.read_verified(flags.descriptor, flags.descriptor_sha256, preview.DESCRIPTOR_LIMIT)
        spec = json.loads(raw, object_pairs_hook=preview.unique_object)
        if not isinstance(spec, dict) or spec.get("size") not in ([640, 480], [384, 256]):
            raise ValueError("Fixed filter requires 640x480 or 384x256")
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Fixed filter preflight failed: {error}", file=sys.stderr)
        return 1
    if validate:
        return subgroup.main(args)

    from mlx_gs.training import compact_loss_experimental as compact_loss

    # The compact trainer resolves its factory inside main, under the inherited lease.
    with patch.object(compact_loss, "make_loss", payload.make_loss):
        return subgroup.main(args)


if __name__ == "__main__":
    raise SystemExit(main())
