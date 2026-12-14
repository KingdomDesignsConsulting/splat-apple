"""CPU preparation of paired offscreen clipping experiments. No in-place app edits.
Run beside the pinned Flight sources with -IB. Use guard.py separately for each benchmark.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

SOURCE = {
    "Bench.swift":"59383418d8f01bda7cb805c3709afd8aaedf3e44ba2e6aa5eab14e05746432e5",
    "Engine.swift":"d3bbb827368d83834b7d36e39d4b48f7a54c2de15ee0fc9aac264ba56cc297da",
    "Entry.swift":"a5a8f88e8e8810e6c1873f716bf3b870e2066d99bc8afba98ec9c55614d13a67",
    "Navigation.swift":"330fc528b317d573ccb9bcd2bf3ce7fc11ed120697bb755208320b5f1c04d8dd",
    "Scene.swift":"e63b2984c7d9ee5007b5dbbe8f38d22e83adee24447fe1060d4a8e4cd1bdb1b4",
    "Studio.swift":"66031a9b9c30a90f124eef71cdf68606dee188376000b626977211806054c5a3",
    "check.py":"25e85935cd3535f3c28d3a47c45b612e292a5a51d43465cd448bf2206663f7c1",
    "build.sh":"24d06c91f02764a4b39e0c908eb0ebb185863dbc4c79d8107eb6876ef2640b38",
    "guard.py":"638f82a772cc37d8e3ef266dc7a7b4fca0beddf7fade135c9ecf96ffcf765c10",
}
REPORT = "c2c4b9fc9151e8c5f08fc5c95628c344d48b2878e2746b67520daab4ba1287c5"
PINS = "c8a0b4695504a57e50e12cd6175aaec3b227a47473042d71c095f0ebda5fdaa8"
BIN = "Splat Apple.app/Contents/MacOS/SplatApple"


def require(value, label):
    if not value:
        raise ValueError(label)


def digest(path):
    require(path.is_file() and not path.is_symlink(), "Missing file")
    return sha256(path.read_bytes()).hexdigest()


def sub(text, old, new):
    require(text.count(old) == 1, "Stale source " + old)
    return text.replace(old, new)


def fade(engine):
    # A signed edge distance interpolated by the hardware, never abs(side) at the vertex.
    # Width grows continuously with attenuation or proximity to the 128-pixel cap.
    engine = sub(engine, "    float2 normalized;", """    float2 normalized;
    float2 side;
    float2 fadeWidth [[flat]];""")
    engine = sub(engine, "    v.correlation =", """    v.side = side;
    float2 cap = smoothstep(float2(120.f), float2(128.f), p.extentAndCorrelation.xy);
    float pressure = smoothstep(0.f, 0.12f, 1.f - viewport.z);
    v.fadeWidth = max(float2(0.0001f), 0.12f * max(cap, float2(pressure)));
    v.correlation =""")
    return sub(engine, "    return float4(v.color.rgb, alpha);", """    // Apply after the original opacity floor to avoid a new hard inner cutoff.
    float2 weight = smoothstep(float2(0.f), v.fadeWidth, 1.f - abs(v.side));
    return float4(v.color.rgb, alpha * min(weight.x, weight.y));""")


def bounds(engine):
    # A covariance ellipse d^T C^-1 d <= t^2 has exact axial half spans t*sqrt(C_ii).
    # Retain the 128 px and 3.33 sigma limits, leave conservative subpixel slack.
    return sub(engine, "let ex = min(128, 3.33*sx), ey = min(128, 3.33*sy)", """let rAlpha = sqrt(max(0, 2 * logf(255 * s.color.w)))
            let ex = min(128, min(3.33*sx, (rAlpha + 0.0001)*sx + 0.015625))
            let ey = min(128, min(3.33*sy, (rAlpha + 0.0001)*sy + 0.015625))""")


WIDE = """        let approach = 0.5 * (1 - cos(t))
        let angle = 0.24*sin(t)
        var p = start
        p.right = cos(angle)*start.right - sin(angle)*start.forward
        p.forward = sin(angle)*start.right + cos(angle)*start.forward
        p.eye = start.eye + (0.16*rms*sin(t))*start.right
        p.eye += (0.04*rms*sin(2*t))*start.down
        p.eye += (0.25*rms*approach)*start.forward
        p.lens = scene.poses[anchors[0]].scaled(w,h,zoom: 1 + 0.5*approach).lens
        return p"""


def bench(text, arm, route):
    if route == "wide":
        begin = text.index("        let angle = 0.04*sin(t)")
        text = sub(text, text[begin:text.index("        return p", begin)+len("        return p")], WIDE)
    text = sub(text, "    var motion =", """    var crops = [String]()
    var poses = [[Float]]()
    var motion =""")
    text = sub(text, "        times.append(sample.ms)", """        let camera = path(i)
        let lens = camera.lens
        let axes = [camera.right, camera.down, camera.forward, camera.eye]
        poses.append(axes.flatMap { [$0.x,$0.y,$0.z] } + [lens.x,lens.y,lens.z,lens.w])
        if (78..<102).contains(i) {
            var crop = Data(count: 320*180*4)
            crop.withUnsafeMutableBytes { region in
                let rect = MTLRegionMake2D(w/2-160, h/2-90, 320, 180)
                worker.texture.getBytes(region.baseAddress!, bytesPerRow: 320*4, from:rect, mipmapLevel:0)
            }
            crops.append(crop.base64EncodedString())
        }
        times.append(sample.ms)""")
    return sub(text, '        "anchors": anchors,', f"""        "arm": "{arm}", "route": "{route}", "centerBGRA": crops, "poses": poses,
        "anchors": anchors,""")


def generate(src, out, arm, route):
    out.mkdir(mode=0o700)
    require({name:digest(src/name) for name in SOURCE} == SOURCE, "Unverified Flight inputs")
    for name in SOURCE:
        if name == "guard.py":
            continue
        text = (src/name).read_text()
        if name == "Engine.swift" and arm != "control":
            text = fade(text)
            if arm == "candidate":
                text = bounds(text)
        if name == "Bench.swift":
            text = bench(text, arm, route)
        (out/name).write_text(text)
    return {p.name:digest(p) for p in sorted(out.iterdir())}


def build(args):
    root = args.out.resolve()
    report = args.report.resolve(strict=True)
    require(digest(report) == REPORT, "765 training receipt")
    require(not args.out.is_symlink(), "Invalid destination")
    root.mkdir(mode=0o700)
    src, dest = root/"src", root/"Build"
    hashes = generate(args.src, src, args.arm, args.route)
    check = [sys.executable, "-IB", src/"check.py", "--report", report, "--report-sha256", REPORT]
    with (root/"build.log").open("xb") as log:
        def run(argv):
            subprocess.run(argv, check=True, timeout=120, stdout=log, stderr=subprocess.STDOUT)
        run(check+["--pins-out", root/"Pins.swift"])
        require(digest(root/"Pins.swift") == PINS, "Pins")
        run(["bash", src/"build.sh", report.parent, dest, root/"Pins.swift"])
        run(check+["--build", dest, "--out", root/"check.json"])
    require({p.name:digest(p) for p in sorted(src.iterdir())} == hashes, "Source mutation")
    receipt = dict(status="PASS", arm=args.arm, route=args.route, sources=hashes, control=SOURCE,
                   generator=digest(Path(__file__)), report=REPORT, pins=PINS, binary=digest(dest/BIN),
                   checks=digest(root/"check.json"), inventory=digest(dest/"Checks/sha256.txt"))
    (root/"receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2)+"\n")
    print(receipt["binary"], digest(root/"receipt.json"))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--arm", choices=["control", "candidate"], required=True)
    p.add_argument("--route", choices=["legacy", "wide"], required=True)
    p.add_argument("--out", type=Path, required=True)
    build(p.parse_args())

