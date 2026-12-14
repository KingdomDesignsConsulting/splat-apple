import MetalKit
import simd
import Darwin

// Instrument only the explicit supervised path. One fresh process per scene and sample.
@MainActor final class Pacing {
    struct Row: Codable {
        var slot = -1, anchor = -1, width = 0, height = 0
        var visible = 0, area = 0, allocated = 0, peakRSS = 0
        var scale: Float = 0
        var pose = [Float]()
        var began = 0.0, drawable = 0.0, encoded = 0.0, submitted = 0.0
        var gpuStart = 0.0, gpuEnd = 0.0, completed = 0.0
        var presented = -1.0, callback = 0.0
        var projectionMS = 0.0, sortMS = 0.0
    }
    static let enabled = CommandLine.arguments.dropFirst().first == "--pace"
    static let slots = 600
    var rows = Array(repeating: Row(), count:slots)
    var next = 0
    let name:String
    let width:Int
    let anchors:[Int]
    let unit:Float
    let points:Int
    let poses:[Pose]

    init(_ scene:Scene) {
        name = scene.name
        points = scene.points.count
        poses = scene.poses
        width = Self.enabled ? Int(CommandLine.arguments[3])! : 1280
        anchors = name == "room" ? [138,168] : [90,49]
        unit = sqrt(scene.poses.reduce(Float.zero) {
            $0 + simd_length_squared($1.eye - scene.center)
        } / Float(scene.poses.count))
    }

    func pose(_ i:Int) -> Pose {
        let base = poses[anchors[i/300]]
        let t = 2*Float.pi*Float(i%300)/300
        let reach = 0.5*(1-cos(t))
        let sign: Float = i < 300 ? 1 : -1
        let yaw = sign*0.24*sin(t), pitch = 0.075*sin(2*t)
        var p = base
        p.right = cos(yaw)*base.right - sin(yaw)*base.forward
        let ahead = cos(yaw)*base.forward + sin(yaw)*base.right
        p.forward = cos(pitch)*ahead + sin(pitch)*base.down
        p.down = cos(pitch)*base.down - sin(pitch)*ahead
        p.eye += (sign*0.16*unit*sin(t))*base.right
        p.eye += (0.04*unit*sin(2*t))*base.down
        p.eye += (0.25*unit*reach)*base.forward
        return p.scaled(width,width*9/16,zoom:1+0.5*reach)
    }

    func observe(_ texture:CAMetalDrawable, _ command:MTLCommandBuffer,
                 _ engine:Engine, _ scene:String, _ camera:Pose,
                 _ begin:Double, _ obtained:Double, _ encoded:Double) {
        let i = next, t = texture.texture
        guard i < Self.slots, scene == name, t.width == width, t.height == width*9/16,
              t.device.name == "Apple M4", (try? requireBenchLease()) != nil,
              t.device.currentAllocatedSize <= 13 << 30 else { exit(3) }
        var usage = rusage()
        guard getrusage(RUSAGE_SELF,&usage) == 0, usage.ru_maxrss <= 13 << 30 else { exit(4) }
        var row = Row()
        row.slot = i
        row.anchor = anchors[i/300]
        row.width = t.width
        row.height = t.height
        row.allocated = t.device.currentAllocatedSize
        row.peakRSS = usage.ru_maxrss
        row.visible = engine.lastVisible
        row.area = engine.lastArea
        row.scale = engine.lastScale
        row.projectionMS = engine.projectionMS
        row.sortMS = engine.sortMS
        row.began = begin
        row.drawable = obtained
        row.encoded = encoded
        let axes = [camera.right,camera.down,camera.forward,camera.eye]
        let k = camera.lens
        row.pose = axes.flatMap { [$0.x,$0.y,$0.z] } + [k.x,k.y,k.z,k.w]
        rows[i] = row
        texture.addPresentedHandler { [weak self] actual in
            let value = actual.presentedTime
            let time = CACurrentMediaTime()
            DispatchQueue.main.async {
                guard let self else { return }
                guard self.rows[i].presented == -1 else { exit(7) }
                self.rows[i].presented = value
                self.rows[i].callback = time
            }
        }
        command.addCompletedHandler { [weak self] cb in
            let first = cb.gpuStartTime, last = cb.gpuEndTime
            let time = CACurrentMediaTime()
            guard cb.status == .completed && cb.error == nil else { exit(5) }
            DispatchQueue.main.async {
                guard let self else { return }
                self.rows[i].gpuStart = first
                self.rows[i].gpuEnd = last
                self.rows[i].completed = time
            }
        }
        rows[i].submitted = CACurrentMediaTime()
        next += 1
    }

    func drain() {
        guard rows.allSatisfy({ $0.presented >= 0 && $0.completed > 0 }) else { return }
        guard (try? requireBenchLease()) != nil else { exit(3) }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(rows) else { exit(6) }
        print("PACE", name, width, points, getpid())
        print(String(decoding:data,as:UTF8.self))
        print("PASS pace")
        fflush(stdout)
        exit(0)
    }
}
