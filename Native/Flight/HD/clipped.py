"""Opt-in Swift CPU planner variant over pinned HD sources. No build or GPU side effects."""
from hashlib import sha256

ENGINE = "df78cbd5a7ca5538a9a1bc71527ccc632fdfaf45f5e94915c217460222476fcb"
HD = "fbaa92678ac9cf626e82396c32bef24707761df279a681e58c332984398d2284"

# For an axis-aligned rectangle and scale f in [0,1], covered integer centers
# number at most 1 + clipped length. Add 1/64 pixel on each side. At an interior
# center, each side contributes min(f*extent,distance). Choosing either term is
# conservative, so use the tighter one at f=.5. An exterior center contributes
# max(0,f*extent-distance), bounded by f*max(0,extent-distance) by convexity.
# Multiplying nonnegative affine bounds gives one quadratic for the whole scene.
SPAN = """
    @inline(__always)
    private static func span(_ center:Float, _ extent:Float, _ end:Float) -> (Double,Double) {
        let d = min(Double(center), Double(end)-Double(center))
        let e = Double(extent)
        if d < 0 { return (1.03125, max(0, e+d)) }
        // Only one clipped side is possible for HD (shortest axis >= 1080).
        if d < 0.5*e { return (1.03125+d, e) }
        return (1.03125, 2*e)
    }
"""

ACCUMULATE = """            if hd {
                let (ax,bx) = Self.span(u,ex,Float(width-1))
                let (ay,by) = Self.span(v,ey,Float(height-1))
                // Bound fixed cost even for 400k coincident corner splats.
                // The full rectangle remains a valid fallback upper bound.
                if ax*ay > 64 {
                    constant += 1.03125*1.03125
                    linear += 2.0625 * (Double(ex)+Double(ey))
                    quadratic += 4 * Double(ex) * Double(ey)
                } else {
                    constant += ax*ay
                    linear += ax*by + ay*bx
                    quadratic += bx*by
                }
            } else {
                quadratic += 4 * Double(ex) * Double(ey)
                linear += 2 * (Double(ex) + Double(ey))
            }"""


def optimize(text):
    if sha256(text.encode()).hexdigest()!=ENGINE:
        raise ValueError("Unexpected 605 source")
    edits = [
        ("    mutating func generate(",SPAN+"\n    mutating func generate("),
        ("var quadratic = 0.0, linear = 0.0","""var quadratic = 0.0, linear = 0.0, constant = 0.0
        let hd = width >= 1920"""),
        ("let ex = min(128, 3.33*sx), ey = min(128, 3.33*sy)","""var ex = min(128, 3.33*sx), ey = min(128, 3.33*sy)
            if hd {
                // The fragment cutoff is opacity * exp(-d²/2) >= 1/255.
                let r = sqrt(max(0,2*logf(255*s.color.w))) + 0.001
                ex = min(ex,r*sx+0.015625)
                ey = min(ey,r*sy+0.015625)
            }"""),
        ("""            quadratic += 4 * Double(ex) * Double(ey)
            linear += 2 * (Double(ex) + Double(ey))""", ACCUMULATE),
        ("let room = Double(Self.budget - visible)","""let overhead = hd ? Int(ceil(constant)) : visible
        guard overhead < Self.budget else { throw EngineError.invalidTarget }
        let room = Double(Self.budget - overhead)"""),
        ("linear)*f)) + visible","linear)*f)) + overhead"),
    ]
    for old,new in edits:
        if text.count(old)!=1:
            raise ValueError("Planner drift")
        text=text.replace(old,new)
    return text


def sources():
    import hd
    from pathlib import Path
    if sha256(Path(hd.__file__).read_bytes()).hexdigest()!=HD:
        raise ValueError("Unexpected HD source")
    data=hd.sources()
    data["Engine.swift"]=optimize(data["Engine.swift"])
    return data

