"""Extract exact proposed source frames without sharpening or altering originals."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from time import monotonic

from PIL import Image

from bridge661 import FFMPEG, digest, need, write


def expression(indices):
    if len(indices) == 1:
        return f"eq(n,{indices[0]})"
    mid = len(indices) // 2
    return f"if(lt(n,{indices[mid]}),{expression(indices[:mid])},{expression(indices[mid:])})"


def read(path, pin):
    need(digest(path) == pin, "Receipt changed")
    return json.loads(path.read_bytes())


def main(args):
    start = monotonic()
    os.umask(0o077)
    source = read(args.bridge, args.bridge_pin)
    selection = read(args.selection, args.selection_pin)
    need(source["status"] == selection["status"] == "PASS" and
         digest(args.video) == source["video"], "Wrong training video")
    old = {x["name"]: x for x in source["originals"]}
    known = {x["source_frame"] for x in source["frames"]}
    proposed = sorted(selection["proposals"], key=lambda x: x["source_frame"])
    need(len(proposed) <= len(old) and len({x["name"] for x in proposed}) == len(proposed) and
         len({x["source_frame"] for x in proposed}) == len(proposed), "Ambiguous proposals")
    for item in proposed:
        name, old_frame, index = (item[k] for k in ("name", "original_frame", "source_frame"))
        need(re.fullmatch(r"LivingRoom_[0-9]{4}\.jpg", name) and old[name]["source_frame"] == old_frame and
             index in known and index // 20 == old_frame // 20, "Proposal outside its original time window")
    args.out.mkdir(mode=0o700)
    extracted = args.out / "images"
    extracted.mkdir()
    if proposed:
        raw = args.out / "raw"
        raw.mkdir()
        select = expression([x["source_frame"] for x in proposed]).replace(",", r"\,")
        filters = (f"select={select},scale=out_primaries=bt709:out_transfer=linear,format=gbrpf32le,"
                   "tonemap=hable:desat=2,scale=out_primaries=bt709:out_transfer=srgb:"
                   "out_color_matrix=bt601:out_range=full,format=yuvj420p")
        with (args.out / "encode.log").open("xb") as log:
            subprocess.run([FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "warning", "-threads", "4",
                            "-i", args.video, "-map", "0:v:0", "-an", "-sn", "-dn", "-filter_threads", "2",
                            "-vf", filters, "-fps_mode", "passthrough", "-threads", "2", "-q:v", "2",
                            "-map_metadata", "-1", "-start_number", "0", "-n", raw/"Candidate_%06d.jpg"],
                           stderr=log, timeout=450, check=True)
        files = sorted(raw.glob("*.jpg"))
        need(len(files) == len(proposed), "Incomplete frame extraction")
        for i, (file, proposal) in enumerate(zip(files, proposed, strict=True)):
            need(file.name == f"Candidate_{i:06d}.jpg", "Unexpected decoder sequence")
            with Image.open(file) as photo:
                need(photo.size == (3840, 2160) and photo.format == "JPEG", "Unexpected photo format")
                photo.load()
            final = extracted / proposal["name"]
            os.link(file, final)
            proposal["sha256"] = digest(final)
    write(args.out / "report.json", dict(status="PASS", scope="Original-time-slot JPEG replacement candidates",
          photos=proposed, bridge=args.bridge_pin, selection=args.selection_pin, video=source["video"],
          size=[3840, 2160], evaluation_reads=0, sharpening=False,
          elapsed=monotonic()-start, source=digest(Path(__file__))))
    print(f"Verified {len(proposed)} 4K replacement candidates", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("video", "bridge", "selection", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--bridge-pin", required=True)
    cli.add_argument("--selection-pin", required=True)
    main(cli.parse_args())
