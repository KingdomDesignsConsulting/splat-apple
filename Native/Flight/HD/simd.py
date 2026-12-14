"""Single-thread, four-lane CPU projection for the frozen 605 HD planner.
The caller retains the original allocation, bounds, renderer and all guards.
"""
from hashlib import sha256

ENGINE = "df78cbd5a7ca5538a9a1bc71527ccc632fdfaf45f5e94915c217460222476fcb"


def optimize(engine_text):
    if sha256(engine_text.encode()).hexdigest() != ENGINE:
        raise ValueError("Expected pinned 605 engine")
    start = engine_text.index("struct FlightPlan")
    end = engine_text.index("final class Engine")
    return engine_text[:start] + PLAN + engine_text[end:]


PLAN = """struct FlightPlan {
    typealias Key = SIMD2<UInt32>
    static let budget = 48_000_000
    private(set) var projectionMS = 0.0
    private(set) var sortMS = 0.0
    private var scratch: [Key]
    private var low = [Int32](repeating: 0, count: 65536)
    private var high = [Int32](repeating: 0, count: 65536)
    private(set) var visible = 0
    private(set) var area = 0
    private(set) var scale: Float = 1

    init(capacity: Int) throws {
        guard (1...400_000).contains(capacity) else { throw EngineError.population }
        scratch = [Key](repeating: .zero, count: capacity)
    }

    @inline(__always)
    private static func covariance(_ s: Splat, _ v: SIMD3<Float>) -> SIMD3<Float> {
        let b=s.cross, d=s.diag
        return (V3(d.x,b.x,b.y)*v.x + V3(b.x,d.y,b.z)*v.y) + V3(b.y,b.z,d.z)*v.z
    }

    mutating func generate(_ points: UnsafeBufferPointer<Splat>, _ pose: Pose,
                           width: Int, height: Int,
                           projections: UnsafeMutableBufferPointer<SIMD4<Float>>,
                           order: UnsafeMutableBufferPointer<Key>) throws {
        guard points.count == scratch.count, projections.count == points.count*2,
              order.count == points.count, ((width == 64 && height == 36) || ([640,1280,1920,3840].contains(width) && height == width*9/16))
        else { throw EngineError.invalidTarget }
        let lens = pose.lens
        guard lens.x > 0, lens.y > 0, all(abs(lens) .< SIMD4(repeating: 1e7)),
              all(abs(pose.eye) .< SIMD3(repeating: Float.greatestFiniteMagnitude)),
              [pose.right, pose.down, pose.forward].allSatisfy({ abs(simd_length_squared($0)-1) < 0.002 }),
              abs(simd_dot(pose.right, pose.down)) < 0.002,
              abs(simd_dot(pose.right, pose.forward)) < 0.002,
              abs(simd_dot(pose.down, pose.forward)) < 0.002
        else { throw EngineError.invalidPose }

        // Buffers are nonempty by the population and matching-count guards.
        // Four lanes follow original row order. Keep division, dot reduction
        // order, scale accumulation and both stable radix passes unchanged.
        let pointsBase = points.baseAddress!
        let p = projections.baseAddress!
        let keys = order.baseAddress!
        let start = DispatchTime.now().uptimeNanoseconds
        visible = 0
        try low.withUnsafeMutableBufferPointer { lbuf in
            try high.withUnsafeMutableBufferPointer { hbuf in
                try scratch.withUnsafeMutableBufferPointer { sbuf in
                    let lo=lbuf.baseAddress!, hi=hbuf.baseAddress!, temporary=sbuf.baseAddress!
                    lo.update(repeating:0,count:65536)
                    hi.update(repeating:0,count:65536)
                    var quadratic = 0.0, linear = 0.0
                    let unit=V4(repeating:1)
                    let ux=Float(width-1),vy=Float(height-1)
                    let stop=points.count & ~3
                    var begin=0
                    while begin<stop {
                        let i=begin
                        begin += 4
                        let s0=pointsBase[i],s1=pointsBase[i+1],s2=pointsBase[i+2],s3=pointsBase[i+3]
                        let X=V4(s0.center.x,s1.center.x,s2.center.x,s3.center.x)-pose.eye.x
                        let Y=V4(s0.center.y,s1.center.y,s2.center.y,s3.center.y)-pose.eye.y
                        let Z=V4(s0.center.z,s1.center.z,s2.center.z,s3.center.z)-pose.eye.z
                        let z=(X*pose.forward.x+Y*pose.forward.y)+Z*pose.forward.z
                        if !any(z .> 0.01) {continue}
                        let x=((X*pose.right.x+Y*pose.right.y)+Z*pose.right.z)/z
                        let y=((X*pose.down.x+Y*pose.down.y)+Z*pose.down.z)/z
                        let u=lens.x*x+lens.z, v=lens.y*y+lens.w
                        let early=(z .> 0.01) .& (u .>= -128) .& (u .<= ux+128) .& (v .>= -128) .& (v .<= vy+128)
                        if !any(early) { continue }
                        let fx=lens.x/z, fy=lens.y/z
                        let jx=fx*(pose.right.x-x*pose.forward.x)
                        let jy=fx*(pose.right.y-x*pose.forward.y)
                        let jz=fx*(pose.right.z-x*pose.forward.z)
                        let kx=fy*(pose.down.x-y*pose.forward.x)
                        let ky=fy*(pose.down.y-y*pose.forward.y)
                        let kz=fy*(pose.down.z-y*pose.forward.z)
                        let xx=V4(s0.diag.x,s1.diag.x,s2.diag.x,s3.diag.x)
                        let yy=V4(s0.diag.y,s1.diag.y,s2.diag.y,s3.diag.y)
                        let zz=V4(s0.diag.z,s1.diag.z,s2.diag.z,s3.diag.z)
                        let xy=V4(s0.cross.x,s1.cross.x,s2.cross.x,s3.cross.x)
                        let xz=V4(s0.cross.y,s1.cross.y,s2.cross.y,s3.cross.y)
                        let yz=V4(s0.cross.z,s1.cross.z,s2.cross.z,s3.cross.z)
                        let a0=xx*jx+xy*jy+xz*jz
                        let a1=xy*jx+yy*jy+yz*jz
                        let a2=xz*jx+yz*jy+zz*jz
                        let a=jx*a0+jy*a1+jz*a2+0.3
                        let b=kx*a0+ky*a1+kz*a2
                        let b0=xx*kx+xy*ky+xz*kz
                        let b1=xy*kx+yy*ky+yz*kz
                        let b2=xz*kx+yz*ky+zz*kz
                        let c=kx*b0+ky*b1+kz*b2+0.3
                        let sx=a.squareRoot(),sy=c.squareRoot()
                        let ex=simd.min(V4(repeating:128),3.33*sx)
                        let ey=simd.min(V4(repeating:128),3.33*sy)
                        let good=early .& (u+ex .>= 0) .& (u-ex .<= ux) .& (v+ey .>= 0) .& (v-ey .<= vy)
                        if !any(good) {continue}
                        let r=simd.min(unit,simd.max(-unit,(b/sx)/sy))
                        let p0=unit/sx,p1=unit/sy,p2=unit/simd.max(V4(repeating:1e-6),unit-r*r)
                        for lane in 0..<4 where good[lane] {
                            let id=i+lane
                            guard pointsBase[id].color.w >= 1.0/255.0, z[lane].isFinite, a[lane]>0, c[lane]>0,
                                  a[lane].isFinite,b[lane].isFinite,c[lane].isFinite else {continue}
                            p[2*id]=V4(u[lane],v[lane],p0[lane],p1[lane])
                            p[2*id+1]=V4(ex[lane],ey[lane],r[lane],p2[lane])
                            let key = ~z[lane].bitPattern
                            keys[visible]=Key(key,UInt32(id))
                            lo[Int(key&65535)] += 1
                            hi[Int(key>>16)] += 1
                            visible+=1
                            quadratic+=4*Double(ex[lane])*Double(ey[lane])
                            linear+=2*(Double(ex[lane])+Double(ey[lane]))
                        }
                    }
                    // One to three unpaired rows use the original scalar tail.
                    for i in stop..<points.count {

                        let s = pointsBase[i]
                        if s.color.w < 1.0/255.0 { continue }
                        let delta = SIMD3(s.center.x, s.center.y, s.center.z) - pose.eye
                        let z = simd_dot(delta, pose.forward)
                        guard z > 0.01, z.isFinite else { continue }
                        let x = simd_dot(delta, pose.right)/z
                        let y = simd_dot(delta, pose.down)/z
                        let u = lens.x*x + lens.z, v = lens.y*y + lens.w
                        guard u >= -128, u <= Float(width-1)+128, v >= -128, v <= Float(height-1)+128 else { continue }
                        let j = (lens.x/z) * (pose.right - x*pose.forward)
                        let k = (lens.y/z) * (pose.down - y*pose.forward)
                        let sj = Self.covariance(s, j), sk = Self.covariance(s, k)
                        let a = simd_dot(j, sj) + 0.3, b = simd_dot(k, sj), c = simd_dot(k, sk) + 0.3
                        guard a > 0, c > 0, a.isFinite, b.isFinite, c.isFinite else { continue }
                        let sx = sqrt(a), sy = sqrt(c)
                        let ex = min(128, 3.33*sx), ey = min(128, 3.33*sy)
                        guard u+ex >= 0, u-ex <= Float(width-1), v+ey >= 0, v-ey <= Float(height-1) else { continue }
                        let r = min(1, max(-1, (b/sx)/sy))
                        p[2*i] = SIMD4(u, v, 1/sx, 1/sy)
                        p[2*i+1] = SIMD4(ex, ey, r, 1/max(1e-6, 1-r*r))
                        // Positive float bit patterns are monotone. Complement to sort far to near.
                        let key = ~z.bitPattern
                        keys[visible] = Key(key, UInt32(i))
                        lo[Int(key & 65535)] += 1
                        hi[Int(key >> 16)] += 1
                        visible += 1
                        quadratic += 4 * Double(ex) * Double(ey)
                        linear += 2 * (Double(ex) + Double(ey))
                    }

                    // Sum conservative pixel footprints (2*s*ex+1)(2*s*ey+1). If necessary
                    // shrink the clipping rectangles uniformly, never drop a tail of rows.
                    let room = Double(Self.budget - visible)
                    scale = quadratic + linear <= room ? 1 :
                        Float(2*room / (linear + sqrt(linear*linear + 4*quadratic*room))).nextDown
                    let f = Double(scale)
                    area = Int(ceil((quadratic*f+linear)*f)) + visible
                    guard area <= Self.budget else { throw EngineError.invalidTarget }
                    let split = DispatchTime.now().uptimeNanoseconds
                    projectionMS = Double(split-start)/1e6
                    defer { sortMS = Double(DispatchTime.now().uptimeNanoseconds-split)/1e6 }
                    if visible < 2 { return }
                    var left: Int32 = 0, right: Int32 = 0
                    for i in 0..<65536 {
                        let l = lo[i], h = hi[i]
                        lo[i] = left
                        hi[i] = right
                        left += l
                        right += h
                    }
                    for i in 0..<visible {
                        let entry = keys[i], bucket = Int(entry.x & 65535)
                        temporary[Int(lo[bucket])] = entry
                        lo[bucket] += 1
                    }
                    for i in 0..<visible {
                        let entry = temporary[i], bucket = Int(entry.x >> 16)
                        keys[Int(hi[bucket])] = entry
                        hi[bucket] += 1
                    }
                }
            }
        }
    }
}

"""
