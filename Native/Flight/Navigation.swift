import Foundation
import simd

struct Pilot {
    private struct Saved {
        let pose: Pose
        let index: Int
        let zoom, speed: Float
        let pivot: V3?
        let vertical: V3
    }

    private let cameras: [Pose]
    private let home: Int
    private let center: V3
    private let up: V3
    private let unit: Float
    private let samples: [V3]
    private var vertical: V3
    private var pivot: V3?
    private var bookmarks = [Int:Saved]()
    private(set) var pose: Pose
    private(set) var index: Int
    var zoom: Float = 1 {
        didSet { zoom = zoom.isFinite ? min(6, max(0.25, zoom)) : 1 }
    }
    var speed: Float = 1 {
        didSet { speed = speed.isFinite ? min(8, max(0.1, speed)) : 1 }
    }
    var orbit: Bool { pivot != nil }

    init(scene: Scene) {
        cameras = scene.poses
        home = scene.name == "room" ? 138 : 90
        index = home
        pose = scene.poses[home]
        center = scene.center
        up = scene.up
        vertical = up
        unit = max(0.01, scene.poses.map { distance($0.eye, scene.center) }.max() ?? 1)
        // Sample throughout the cloud so a near-camera outlier cannot own the orbit center.
        let step = max(1,(scene.points.count+4095)/4096)
        samples = stride(from: 0, to: scene.points.count, by: step).map { i in
            let p = scene.points[i].center
            return V3(p.x,p.y,p.z)
        }
        reset()
    }

    mutating func go(_ choice: Int) {
        index = ((choice % cameras.count) + cameras.count) % cameras.count
        pose = cameras[index]
        zoom = 1
        speed = 1
        pivot = nil
        // Preserve the exact roll at an authored pose. Keep a fixed horizon
        // for subsequent turns rather than accumulating incremental roll.
        let horizon = up - dot(up, pose.right)*pose.right
        vertical = dot(up, -pose.down) > 0.2 ? normalize(horizon) : -pose.down
    }

    mutating func reset() { go(home) }

    private func aimed(_ direction: V3, at eye: V3) -> Pose {
        var p = pose
        p.eye = eye
        p.forward = normalize(direction)
        p.right = normalize(cross(p.forward, vertical))
        p.down = normalize(cross(p.forward, p.right))
        return p
    }

    mutating func look(_ dx: Float, _ dy: Float) {
        guard dx.isFinite, dy.isFinite, dx != 0 || dy != 0 else { return }
        let sensitivity: Float = 0.003 / zoom
        let yaw = min(0.42, max(-0.42, dx*sensitivity))
        let elevation = asin(min(1, max(-1, dot(pose.forward,vertical))))
        let pitch = min(1.54, max(-1.54, elevation - min(0.42,max(-0.42,dy*sensitivity))))
        let ahead = normalize(cross(vertical,pose.right))
        let heading = ahead*cos(yaw) + pose.right*sin(yaw)
        let forward = normalize(cos(pitch)*heading + sin(pitch)*vertical)
        let eye = pivot.map { $0 - distance($0, pose.eye)*forward } ?? pose.eye
        if distance(eye, center) <= 3*unit { pose = aimed(forward, at: eye) }
    }

    // In orbit mode keep the pivot when dollying and translate it when panning.
    private mutating func travel(_ forward: Float, _ pan: V3) {
        let delta = pivot.map { min(forward, distance(pose.eye, $0) - 0.025*unit) } ?? forward
        let step = pan + delta*pose.forward
        let proposed = pose.eye + step
        guard distance(proposed, center) <= 3*unit else { return }
        pose.eye = proposed
        if let target = pivot { pivot = target + pan }
    }

    mutating func scroll(_ delta: Float) {
        guard delta.isFinite else { return }
        travel(min(0.12, max(-0.12, 0.008*speed*delta))*unit, .zero)
    }

    mutating func advance(_ keys: Set<String>, dt: Float, boost: Bool, slow: Bool) {
        guard dt.isFinite, dt > 0, !keys.isEmpty else { return }
        func input(_ positive: String, _ negative: String) -> Float {
            (keys.contains(positive) ? 1 : 0) - (keys.contains(negative) ? 1 : 0)
        }
        let axes = V3(input("d","a"), input("e","q"), input("w","s"))
        guard length_squared(axes) > 0 else { return }
        let rate: Float = slow ? 0.2 : boost ? 3 : 1
        let step = min(0.1, 0.45 * speed * rate * min(dt, 0.05)) * unit
        let move = normalize(axes)*step
        travel(move.z, move.x*pose.right + move.y*vertical)
    }

    private func depth() -> Float {
        var depths = [Float]()
        for point in samples {
            let v = point - pose.eye
            let z = dot(v,pose.forward)
            if z > 0.01 && length_squared(v-z*pose.forward) < 0.0225*z*z { depths.append(z) }
        }
        if depths.isEmpty { return 0.5*unit }
        depths.sort()
        return min(unit, max(0.04*unit, depths[depths.count/2]))
    }

    mutating func toggleOrbit() {
        if orbit { pivot = nil }
        else { pivot = pose.eye + depth()*pose.forward }
    }

    mutating func focus() {
        let n = samples.count
        guard n > 0 else { return }
        let point = V3(samples.map(\.x).sorted()[n/2], samples.map(\.y).sorted()[n/2],
                       samples.map(\.z).sorted()[n/2])
        let direction = point - pose.eye
        guard length(direction) > 0.025*unit else { return }
        if abs(dot(normalize(direction), vertical)) > 0.999 {
            vertical = normalize(cross(pose.right, normalize(direction)))
            if !vertical.x.isFinite { vertical = up }
        }
        pose = aimed(direction, at: pose.eye)
        zoom = 1
        if orbit { pivot = pose.eye + min(unit,length(direction))*pose.forward }
    }

    mutating func save(_ slot: Int) {
        guard (1...9).contains(slot) else { return }
        bookmarks[slot] = Saved(pose: pose, index: index, zoom: zoom, speed: speed,
                                pivot: pivot, vertical: vertical)
    }

    mutating func recall(_ slot: Int) {
        guard let mark = bookmarks[slot] else { return }
        pose = mark.pose
        index = mark.index
        zoom = mark.zoom
        speed = mark.speed
        pivot = mark.pivot
        vertical = mark.vertical
    }

    static func test(_ scene: Scene) throws {
        var p = Pilot(scene: scene)
        func require(_ ok: Bool) throws {
            guard ok else { throw FlightError.failedTest }
        }
        func same(_ a: Pose, _ b: Pose) -> Bool {
            a.eye == b.eye && a.forward == b.forward && a.down == b.down && a.right == b.right && a.lens == b.lens
        }
        let initial = p.pose
        try require(p.index == (scene.name == "room" ? 138 : 90) && same(initial,scene.poses[p.index]))
        p.go(-1)
        try require(p.index == 254)
        p.go(255)
        try require(p.index == 0)
        for i in scene.poses.indices {
            p.go(i)
            try require(same(p.pose,scene.poses[i]))
            p.look(1,1)
            try require(dot(p.pose.forward,scene.poses[i].right)>0 && dot(p.pose.forward,scene.poses[i].down)>0)
        }
        p.reset()
        p.scroll(1)
        try require(dot(p.pose.eye-initial.eye, initial.forward)>0)
        for (key, axis) in [("w",initial.forward),("s",-initial.forward),("a",-initial.right),
                            ("d",initial.right),("q",-p.vertical),("e",p.vertical)] {
            p.reset()
            p.advance([key], dt: 0.02, boost: false, slow: false)
            try require(dot(p.pose.eye-initial.eye, axis)>0)
        }
        p.reset()
        var paths = [Float]()
        for (boost, slow) in [(false,true),(false,false),(true,false)] {
            p.reset()
            p.advance(["w","a"], dt: 0.02, boost: boost, slow: slow)
            paths.append(distance(p.pose.eye,initial.eye))
        }
        try require(paths[0]<paths[1] && paths[1]<paths[2])
        p.reset()
        p.toggleOrbit()
        guard let target = p.pivot else { throw FlightError.failedTest }
        try require(same(p.pose, initial))
        p.look(50,-24)
        try require(distance(p.pose.eye,initial.eye)>0 && dot(normalize(target-p.pose.eye),p.pose.forward)>0.9999)
        p.zoom = 2
        p.speed = 1.5
        let mark = p.pose
        for slot in 1...9 { p.save(slot) }
        for slot in 1...9 {
            p.reset()
            p.recall(slot)
            try require(p.orbit && p.zoom == 2 && p.speed == 1.5 && same(p.pose, mark))
        }
        p.toggleOrbit()
        p.focus()
        try require(!p.orbit && p.zoom == 1 && p.pose.eye == mark.eye)
        for _ in 0..<1000 {
            p.look(500,500)
            p.advance(["w"], dt: 100, boost: true, slow: false)
        }
        try require(distance(p.pose.eye,p.center) <= 3*p.unit &&
                    length(cross(p.pose.right,p.pose.down)-p.pose.forward) < 0.0001)
        p.look(.nan,.infinity)
        p.scroll(.nan)
        p.advance(["w"], dt: .infinity, boost: false, slow: false)
        p.reset()
        p.recall(10)
        try require(same(p.pose,initial) && p.zoom == 1 && p.speed == 1 && !p.orbit)
    }
}
