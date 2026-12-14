// Compile with the generated candidate Engine.swift, Scene.swift and verified Pins.swift only.
// CPU oracle. No device construction. Never launch GPU work here.
import Foundation
import simd
import CryptoKit

@main struct ClipOracle {
    static func main() throws {
        let pose = Pose(right: V3(1,0,0), down: V3(0,1,0), forward: V3(0,0,1),
                        eye: .zero, lens: V4(40,40,31.5,17.5))
        let bytes = try Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))
        precondition(SHA256.hash(data: bytes).map { String(format:"%02x", $0) }.joined() ==
                     "a37f4edeb950b43af8bf2136e7bca3e40322728c8266cdb6ec59c4b98e48cb65")
        let rows = bytes.withUnsafeBytes { raw in
            (0..<9).map {raw.loadUnaligned(fromByteOffset:$0*64, as:Splat.self)}
        }
        func test(_ data:[Splat], _ w:Int, _ h:Int) throws -> (FlightPlan, [Int], [V4]) {
            var plan = try FlightPlan(capacity:data.count)
            var projections = [V4](repeating:.zero,count:data.count*2)
            var order = [FlightPlan.Key](repeating:.zero,count:data.count)
            try projections.withUnsafeMutableBufferPointer { p in
                try order.withUnsafeMutableBufferPointer { o in
                    try data.withUnsafeBufferPointer { d in
                        try plan.generate(d,pose,width:w,height:h,projections:p,order:o)
                    }
                }
            }
            let indices = order.prefix(plan.visible).map { Int($0.y) }
            var area = 0
            for i in indices {
                let a = projections[2*i+1]
                precondition(a.x <= 128 && a.y <= 128 && a.x > 0 && a.y > 0)
                area += Int(ceil(2*Double(plan.scale)*Double(a.x))) * Int(ceil(2*Double(plan.scale)*Double(a.y)))
            }
            precondition(area <= plan.area && plan.area <= 48_000_000)
            return (plan, indices, projections)
        }
        let (plan, ids, p) = try test(rows,64,36)
        precondition(ids == [1,0,2,3,4,8] && plan.scale == 1)
        // Inverse covariance support half-spans from an independent Float64 Jacobian.
        var checked = 0
        for i in ids {
            let s = rows[i], z = Double(s.center.z)
            let dx = SIMD3<Double>(40/z,0,-40*Double(s.center.x)/(z*z))
            let dy = SIMD3<Double>(0,40/z,-40*Double(s.center.y)/(z*z))
            let m = simd_double3x3(SIMD3(Double(s.diag.x),Double(s.cross.x),Double(s.cross.y)),
                                  SIMD3(Double(s.cross.x),Double(s.diag.y),Double(s.cross.z)),
                                  SIMD3(Double(s.cross.y),Double(s.cross.z),Double(s.diag.z)))
            let a = dot(dx,m*dx)+0.3, b = dot(dx,m*dy), c = dot(dy,m*dy)+0.3
            for y in 0..<36 {
                for x in 0..<64 {
                    let u = Double(x)-31.5-40*Double(s.center.x)/z
                    let v = Double(y)-17.5-40*Double(s.center.y)/z
                    let d = (c*u*u-2*b*u*v+a*v*v)/(a*c-b*b)
                    if Double(s.color.w)*exp(-0.5*d) >= 1/255.0 && d <= 3.33*3.33 {
                        precondition(abs(u) <= Double(p[2*i+1].x) && abs(v) <= Double(p[2*i+1].y))
                        checked += 1
                    }
                }
            }
        }
        precondition(checked > 0)
        // BGRA8Unorm is a direct normalized code blend. No sRGB transfer function.
        func over(_ a:Double, _ b:Double) -> Int { Int((255*a+b*0.5).rounded(.toNearestOrEven)) }
        precondition(over(0.5,0) == 128 && over(0,128) == 64)
        precondition(Int((255*(1.055*pow(0.5,1/2.4)-0.055)).rounded()) == 188)
        // Boundary at a highly shortened unit-opacity face, monotonic continuous fade.
        func cubic(_ t:Double) -> Double {
            let u = min(1,max(0,t))
            return u*u*(3-2*u)
        }
        var last = 1.0
        let jump = exp(-0.5*pow(3.33*0.55,2))
        for i in 0...10000 {
            let x = Double(i)/10000
            let value = cubic((1-x)/0.12)
            precondition(value <= last && last-value <= 0.00126)
            last = value
        }
        precondition(last == 0 && jump > 0.18 && cubic(1e-6/0.12)*jump < 1e-9)
        var giant = rows[0]
        giant.diag = V4(100,100,100,0)
        giant.cross = .zero
        let (dense, order, extents) = try test([Splat](repeating:giant,count:400000),1280,720)
        precondition(dense.visible == 400000 && order.elementsEqual(0..<400000))
        precondition(dense.scale > 0 && dense.scale < 0.05 && extents[1].x == 128 && extents[1].y == 128)
        precondition((try? FlightPlan(capacity:400001)) == nil)
        let result:[String:Any] = ["status":"PASS", "order":ids, "supported_samples":checked,
            "area":dense.area, "scale":dense.scale, "count":dense.visible, "hard_jump":jump,
            "fade_limit":last, "half_red_over_black_bgra8":128, "srgb_counterexample":188]
        print(String(decoding:try JSONSerialization.data(withJSONObject:result, options:.sortedKeys),as:UTF8.self))
    }
}

