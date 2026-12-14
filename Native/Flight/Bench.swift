import Foundation
import Metal
import CryptoKit
import Darwin
import simd

private let syntheticSHA = "a37f4edeb950b43af8bf2136e7bca3e40322728c8266cdb6ec59c4b98e48cb65"

private func hashFrame(_ bytes: Data) -> String {
    SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
}

private func requireBenchLease() throws {
    let env = ProcessInfo.processInfo.environment
    guard let fd = Int32(env["SPLAT_LEASE_FD"] ?? ""), fd >= 3,
          let pid = Int32(env["SPLAT_LEASE_PID"] ?? ""), pid > 1, pid == getppid() else {
        throw FlightError.unavailable
    }
    let location = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Caches/SplatApple/gpu-experiment.lock")
    let probe = open(location.path, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW)
    guard probe >= 0 else { throw FlightError.unavailable }
    defer { close(probe) }
    var held = stat(), actual = stat()
    guard fstat(fd, &held) == 0, fstat(probe, &actual) == 0, (held.st_mode & S_IFMT) == S_IFREG,
          held.st_ino == actual.st_ino, held.st_dev == actual.st_dev,
          flock(probe, LOCK_EX | LOCK_NB) == -1, errno == EWOULDBLOCK else {
        throw FlightError.unavailable
    }
}

private func syntheticPoints(_ url: URL) throws -> [Splat] {
    let fd = open(url.path, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW)
    guard fd >= 0 else { throw FlightError.invalidLibrary }
    let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    defer { try? handle.close() }
    var info = stat()
    guard fstat(fd, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG, info.st_size == 9*64,
          let bytes = try handle.read(upToCount: 9*64+1), bytes.count == 9*64,
          hashFrame(bytes) == syntheticSHA else { throw FlightError.invalidLibrary }
    return bytes.withUnsafeBytes { raw in
        (0..<9).map { raw.loadUnaligned(fromByteOffset: $0*64, as: Splat.self) }
    }
}

private final class Instrument {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let texture: MTLTexture
    let renderer: Engine

    init(_ points: [Splat], width: Int, height: Int) throws {
        try requireBenchLease()
        guard let gpu = MTLCreateSystemDefaultDevice(), gpu.name == "Apple M4",
              let q = gpu.makeCommandQueue(maxCommandBufferCount: 1) else { throw FlightError.unavailable }
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm,
                                                            width: width, height: height, mipmapped: false)
        desc.storageMode = .shared
        desc.usage = .renderTarget
        guard let target = gpu.makeTexture(descriptor: desc) else { throw FlightError.unavailable }
        device = gpu
        queue = q
        texture = target
        renderer = try Engine(device: gpu, points: points)
    }

    func draw(_ camera: Pose) throws -> (ms: Double, allocated: Int, rss: Int) {
        try autoreleasepool {
            let start = DispatchTime.now().uptimeNanoseconds
            guard let cb = queue.makeCommandBuffer() else { throw FlightError.unavailable }
            try renderer.encode(cb, target: texture, camera: camera)
            cb.commit()
            cb.waitUntilCompleted()
            let elapsed = DispatchTime.now().uptimeNanoseconds - start
            let bytes = device.currentAllocatedSize
            var usage = rusage()
            let limit = 13 << 30
            guard cb.status == .completed, cb.error == nil, elapsed > 0,
                  getrusage(RUSAGE_SELF, &usage) == 0, usage.ru_maxrss > 0, usage.ru_maxrss <= limit,
                  bytes > 0, bytes <= limit, renderer.lastVisible > 0,
                  renderer.lastArea <= FlightPlan.budget else { throw FlightError.failedTest }
            return (Double(elapsed)/1e6, bytes, usage.ru_maxrss)
        }
    }

    func capture(_ url: URL) throws -> String {
        let w = texture.width, h = texture.height
        var raw = Data(count: w*h*4)
        raw.withUnsafeMutableBytes { data in
            texture.getBytes(data.baseAddress!, bytesPerRow: w*4, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        }
        guard stride(from: 3, to: raw.count, by: 4).allSatisfy({ raw[$0] == 255 }),
              raw.enumerated().contains(where: { $0.offset % 4 != 3 && $0.element != 0 }) else {
            throw FlightError.failedTest
        }
        try raw.write(to: url, options: .withoutOverwriting)
        return hashFrame(raw)
    }
}

private func percentile(_ ordered: [Double], _ percent: Int) -> Double {
    let scaled = (ordered.count-1) * percent
    let left = scaled / 100, fraction = Double(scaled % 100)
    return (ordered[left]*(100-fraction) + ordered[left+1]*fraction)/100
}

func runBench(_ args: [String]) throws {
    umask(0o077)
    try requireBenchLease()
    if args.count == 3, args[0] == "--synthetic" {
        let points = try syntheticPoints(URL(fileURLWithPath: args[1]))
        let destination = URL(fileURLWithPath: args[2])
        var info = stat()
        guard lstat(destination.path, &info) != 0 && errno == ENOENT else { throw FlightError.invalidArguments }
        let worker = try Instrument(points, width: 64, height: 36)
        let lens = V4(40, 40, 31.5, 17.5)
        let pose = Pose(right: V3(1,0,0), down: V3(0,1,0), forward: V3(0,0,1), eye: .zero, lens: lens)
        let sample = try worker.draw(pose)
        let hash = try worker.capture(destination)
        try requireBenchLease()
        let stats: [String:Any] = [
            "device": worker.device.name, "width": 64, "height": 36,
            "allocated": sample.allocated, "rss": sample.rss, "visible": worker.renderer.lastVisible,
            "area": worker.renderer.lastArea, "attenuation": worker.renderer.lastScale, "sha256": hash
        ]
        let json = try JSONSerialization.data(withJSONObject: stats, options: [.sortedKeys])
        print(String(decoding: json, as: UTF8.self))
        return
    }
    guard args.count == 4, args[0] == "--bench", ["room","kitchen"].contains(args[1]),
          let w = Int(args[2]), [640,1280].contains(w) else { throw FlightError.invalidArguments }
    let h = w*9/16
    let out = URL(fileURLWithPath: args[3], isDirectory: true)
    guard mkdir(out.path, 0o700) == 0 else { throw FlightError.invalidArguments }
    let scene = try Scene(args[1])
    let worker = try Instrument(scene.points, width: w, height: h)
    let anchors = scene.name == "room" ? [138,168] : [90,49]
    var hashes: [String:String] = [:]
    for index in anchors {
        let name = "\(index).bgra"
        _ = try worker.draw(scene.poses[index].scaled(w,h))
        hashes[name] = try worker.capture(out.appendingPathComponent(name))
    }
    let start = scene.poses[anchors[0]].scaled(w,h)
    let rms = sqrt(scene.poses.reduce(Float.zero) { $0 + simd_length_squared($1.eye-scene.center) }
                   / Float(scene.poses.count))
    guard rms.isFinite && rms > 0 else { throw FlightError.invalidLibrary }
    func path(_ i: Int) -> Pose {
        let t = 2*Float.pi*Float(i)/180
        let angle = 0.04*sin(t)
        var p = start
        p.right = cos(angle)*start.right - sin(angle)*start.forward
        p.forward = sin(angle)*start.right + cos(angle)*start.forward
        p.eye = start.eye + (0.02*rms*cos(t))*start.right + (0.01*rms*sin(2*t))*start.down
        return p
    }
    var times = [Double](), warm = [Double](), scale = [Float]()
    var visible = [Int](), area = [Int](), allocated = [Int](), rss = [Int]()
    var motion = Set<String>()
    for i in -12..<180 {
        if i % 16 == 0 { try requireBenchLease() }
        let sample = try worker.draw(path(i))
        if i < 0 {
            warm.append(sample.ms)
            continue
        }
        times.append(sample.ms)
        visible.append(worker.renderer.lastVisible)
        area.append(worker.renderer.lastArea)
        scale.append(worker.renderer.lastScale)
        allocated.append(sample.allocated)
        rss.append(sample.rss)
        if i % 45 == 0 {
            let name = "motion-\(i).bgra"
            let hash = try worker.capture(out.appendingPathComponent(name))
            hashes[name] = hash
            motion.insert(hash)
        }
    }
    try requireBenchLease()
    guard motion.count == 4 else { throw FlightError.failedTest }
    let ordered = times.sorted()
    let values: [String:Any] = [
        "device": worker.device.name, "scene": scene.name, "width": w, "height": h, "points": scene.points.count,
        "frame_count": times.count, "warmups": warm.count, "warmup_ms": warm, "ms": times,
        "median_ms": percentile(ordered, 50), "p95_ms": percentile(ordered, 95), "p99_ms": percentile(ordered, 99),
        "max_ms": ordered.last!, "fps": Double(times.count)*1000/times.reduce(0,+),
        "visible": visible, "area": area, "attenuation": scale, "allocated": allocated, "rss": rss,
        "anchors": anchors, "hashes": hashes, "pid": getpid()
    ]
    let data = try JSONSerialization.data(withJSONObject: values, options: [.sortedKeys])
    try data.write(to: out.appendingPathComponent("stats.json"), options: .withoutOverwriting)
}
