import Foundation
import simd
import CryptoKit

struct Splat {
    var center, color, diag, cross: SIMD4<Float>
}
typealias V3 = SIMD3<Float>
typealias V4 = SIMD4<Float>
struct Pose {
    var right, down, forward, eye: V3
    var lens: V4

    func scaled(_ w: Int, _ h: Int, zoom: Float = 1) -> Pose {
        var result = self
        // Stored lens is centered, in units of one full sensor width.
        result.lens = lens * (Float(w) * zoom) + V4(0,0,Float(w-1)/2,Float(h-1)/2)
        return result
    }
}

enum FlightError: Error { case invalidLibrary, unavailable, invalidArguments, failedTest }

struct Scene {
    struct Poses: Decodable { let width, height: Int; let poses: [[Float]] }
    let name: String
    let points: [Splat]
    let poses: [Pose]
    let up: V3
    let center: V3

    static func verified(_ root: URL, _ name: String, _ pin: String, limit: Int) throws -> Data {
        let url = root.appendingPathComponent(name)
        let info = try url.resourceValues(forKeys: [.isRegularFileKey,.isSymbolicLinkKey,.fileSizeKey])
        guard info.isRegularFile == true, info.isSymbolicLink != true,
              let size = info.fileSize, size > 0, size <= limit else { throw FlightError.invalidLibrary }
        let bytes = try Data(contentsOf: url)
        guard bytes.count == size, SHA256.hash(data: bytes).map({String(format:"%02x",$0)}).joined() == pin
        else { throw FlightError.invalidLibrary }
        return bytes
    }

    init(_ name: String, root: URL = Bundle.main.bundleURL.deletingLastPathComponent().appendingPathComponent("Library")) throws {
        guard ["room","kitchen"].contains(name),
              try root.resourceValues(forKeys:[.isSymbolicLinkKey]).isSymbolicLink != true,
              let bin = pins[name+".bin"], let meta = pins[name+".json"] else { throw FlightError.invalidLibrary }
        self.name = name
        let bytes = try Scene.verified(root,name+".bin",bin,limit:400000*64)
        guard MemoryLayout<Splat>.stride == 64, bytes.count % 64 == 0 else { throw FlightError.invalidLibrary }
        points = bytes.withUnsafeBytes { raw in
            (0..<(bytes.count/64)).map { raw.loadUnaligned(fromByteOffset:$0*64,as:Splat.self) }
        }
        for s in points {
            let a = s.diag, b = s.cross
            let cov = simd_float3x3(V3(a.x,b.x,b.y),V3(b.x,a.y,b.z),V3(b.y,b.z,a.z))
            guard [s.center,s.color,a,b].allSatisfy({simd_length_squared($0).isFinite}),
                  simd_reduce_min(s.color) >= 0, simd_reduce_max(s.color) <= 1,
                  a.x > 0, a.x*a.y > b.x*b.x, simd_determinant(cov) > 0 else { throw FlightError.invalidLibrary }
        }
        let data = try Scene.verified(root,name+".json",meta,limit:1048576)
        let d = try JSONDecoder().decode(Poses.self,from:data)
        guard d.poses.count == 255, (1...4096).contains(d.width), (1...4096).contains(d.height) else { throw FlightError.invalidLibrary }
        poses = try d.poses.map { row in
            guard row.count == 16, row.allSatisfy({$0.isFinite}), row[12]>0, row[13]>0 else { throw FlightError.invalidLibrary }
            func v(_ i:Int) -> V3 { V3(row[i],row[i+1],row[i+2]) }
            let r = v(0), t = v(3), f = v(6)
            guard abs(length(r)-1)<0.001, abs(length(t)-1)<0.001, abs(length(f)-1)<0.001,
                  length(cross(r,t)-f)<0.001 else { throw FlightError.invalidLibrary }
            let k = V4(row[12],row[13],row[14]-Float(d.width-1)/2,row[15]-Float(d.height-1)/2)
            return Pose(right:r, down:t, forward:f, eye:v(9), lens:k/Float(d.width))
        }
        up = normalize(poses.reduce(V3.zero){$0-$1.down})
        center = poses.reduce(V3.zero){$0+$1.eye}/Float(poses.count)
        guard up.x.isFinite else { throw FlightError.invalidLibrary }
    }
}
