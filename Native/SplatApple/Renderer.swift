import Foundation

private struct Receipt: Decodable {
    struct Matrix: Decodable {
        let scene, camera, png, decoded_sha256, png_sha256, checkpoint_sha256, device: String
        let `case`, interactions, step: Int
        let size: [Int]
    }
    let status, phase: String
    let owner_closed: Bool
    let matrix: Matrix
}

// Developer command only. Launch from the trusted, source-verified experiment checkout.
func render(_ record: Record, output: URL, live: Bool) throws -> Frame? {
    let fm = FileManager.default
    let base = URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true)
    let script = base.appendingPathComponent("Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/run_phase485_preview_bridge.py")
    _ = try checkedBytes(script, limit: 128 << 10, expected: "47a7513690f9d3b511e3c3cf1ec91e4331379b40a578514f8a2b3912381c678d")
    try fm.createDirectory(at: output, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
    let report = output.appendingPathComponent("render.json")
    let log = output.appendingPathComponent("launcher.log")
    try Data().write(to: log, options: .withoutOverwriting)
    let stream = try FileHandle(forWritingTo: log)
    defer { try? stream.close() }
    let process = Process()
    let bin = "/opt/homebrew/Caskroom/miniconda/base/envs/splat_apple/bin"
    process.executableURL = URL(fileURLWithPath: bin + "/python")
    process.arguments = ["-B", script.path, "--scene", record.scene, "--case", String(record.index),
                         live ? "--attest-m4" : "--cpu-preflight", "--out", report.path]
    var env = ProcessInfo.processInfo.environment
    for name in env.keys where name.hasPrefix("PHASE") || name.hasPrefix("PYTHON") { env[name] = nil }
    env["PATH"] = bin + ":/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
    env["PYTHONNOUSERSITE"] = "1"
    process.environment = env
    process.standardOutput = stream
    process.standardError = stream
    try process.run()
    process.waitUntilExit()
    guard process.terminationReason == .exit, process.terminationStatus == 0 else {
        throw Verification.file("launcher.log")
    }
    if !live {
        guard let result = try JSONSerialization.jsonObject(with: Data(contentsOf: report)) as? [String: Any],
              result["status"] as? String == "PASS", result["cpu_preflight"] as? Bool == true,
              let jobs = result["jobs"] as? [[String: Any]], jobs.count == 1,
              jobs[0]["scene"] as? String == record.scene, jobs[0]["case"] as? Int == record.index,
              !fm.fileExists(atPath: output.appendingPathComponent("preview.png").path) else {
            throw Verification.file("render.json")
        }
        print("CPU preflight passed for \(record.key)")
        return nil
    }
    let receipt = try JSONDecoder().decode(Receipt.self, from: Data(contentsOf: report))
    let m = receipt.matrix
    guard receipt.status == "PASS", receipt.phase == "485", receipt.owner_closed,
          m.device == "Apple M4", m.scene == record.scene, m.case == record.index,
          m.step == record.step, m.camera == record.camera, m.size == [record.width, record.height],
          m.interactions == record.interactions, m.png == "preview.png",
          m.png_sha256 == record.png, m.decoded_sha256 == record.rgb,
          m.checkpoint_sha256 == record.checkpoint else { throw Verification.image }
    return try Frame(root: output, record: record, file: output.appendingPathComponent("preview.png"))
}
