"""Export chronological training-video proxies without consuming held-out media."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import monotonic

from PIL import Image

WIDTH, HEIGHT, STEP = 1600, 900, 5
FFMPEG = "/opt/homebrew/bin/ffmpeg"
FFPROBE = "/opt/homebrew/bin/ffprobe"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def need(value, reason):
    if not value:
        raise ValueError(reason)


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False, separators=(",", ":"))


def main(args):
    start = monotonic()
    os.umask(0o077)
    need(digest(args.old) == args.old_pin, "Original extraction receipt differs")
    prior = json.loads(args.old.read_bytes())
    need(prior["status"] == "PASS" and digest(args.video) == prior["video_sha256"], "Training video identity differs")
    originals = [dict(name=name, **entry) for name, entry in sorted(prior["photos"].items())]
    for entry in originals:
        need(Path(entry["name"]).name == entry["name"] and entry["source_frame"] % STEP == 0 and
             digest(args.photos / entry["name"]) == entry["sha256"], "Original photo identity changed")
    old = {entry["source_frame"] for entry in originals}
    need(len(old) == len(originals), "Repeated original source frame")
    meta = json.loads(subprocess.check_output([FFPROBE, "-v", "error", "-select_streams", "v:0",
                  "-show_entries", "stream=width,height,nb_frames,color_transfer,color_primaries",
                  "-of", "json", args.video], timeout=45))["streams"][0]
    size = int(meta["width"]), int(meta["height"])
    frames = int(meta["nb_frames"])
    need(size == (3840, 2160) and 1 <= frames <= 20000 and max(old) < frames and
         meta["color_transfer"] == "arib-std-b67" and meta["color_primaries"] == "bt2020",
         "Unexpected source format")
    args.out.mkdir(mode=0o700)
    cache = args.out / "proxies"
    images = args.out / "images"
    cache.mkdir()
    images.mkdir()
    filters = (
        f"select=not(mod(n\\,{STEP})),scale={WIDTH}:{HEIGHT}:out_primaries=bt709:out_transfer=linear,"
        "format=gbrpf32le,tonemap=hable:desat=2,"
        "scale=out_primaries=bt709:out_transfer=srgb:out_color_matrix=bt601:out_range=full,format=yuvj420p")
    with (args.out / "ffmpeg.log").open("xb") as log:
        subprocess.run([FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "warning", "-threads", "4",
                        "-i", args.video, "-map", "0:v:0", "-an", "-sn", "-dn", "-filter_threads",
                        "2", "-vf", filters, "-fps_mode", "passthrough", "-threads", "2",
                        "-c:v", "mjpeg", "-q:v", "2", "-map_metadata", "-1", "-start_number",
                        "0", "-n", cache / "Proxy_%06d.jpg"], stderr=log, check=True, timeout=700)

    proxies, bridge = [], []
    expected = list(range(0, frames, STEP))
    files = sorted(cache.glob("*.jpg"))
    need(len(files) == len(expected), "Unexpected proxy frame count")
    for ordinal, (index, path) in enumerate(zip(expected, files, strict=True)):
        need(path.name == f"Proxy_{ordinal:06d}.jpg", "Unexpected proxy name")
        with Image.open(path) as photo:
            need(photo.format == "JPEG" and photo.size == (WIDTH, HEIGHT), "Invalid proxy dimensions")
            photo.load()
        sha = digest(path)
        proxies.append(dict(name=path.name, source_frame=index, sha256=sha))
        if index not in old:
            name = f"Bridge_{index:06d}.jpg"
            try:
                os.link(path, images / name)
            except OSError:
                shutil.copyfile(path, images / name)
            bridge.append(dict(name=name, source_frame=index, sha256=sha))
    need(len(bridge) + len(originals) == len(proxies) and digest(args.video) == prior["video_sha256"],
         "Bridge set or source video changed")
    write(args.out / "report.json", dict(status="PASS", scope="Training video pose proxies only",
           source=digest(Path(__file__)), old=args.old_pin, video=prior["video_sha256"], source_frames=frames,
           width=WIDTH, height=HEIGHT, step=STEP, originals=originals, frames=bridge, proxies=proxies,
           evaluation_reads=0, elapsed=monotonic()-start))
    print(f"{len(proxies)} proxies, {len(bridge)} new intermediate frames", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("video", "old", "photos", "out"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--old-pin", required=True)
    main(cli.parse_args())
