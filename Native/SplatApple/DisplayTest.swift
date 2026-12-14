import AppKit
import QuartzCore

/// Present each control in a real window and independently rasterize its
/// view at one pixel per point. The check excludes screen and compositor data.
@MainActor
func displayFrame(_ frame: Frame) throws {
    let width = frame.image.width
    let height = frame.image.height
    let rect = NSRect(x: 0, y: 0, width: width, height: height)
    let view = FrameView(frame: rect)
    view.image = frame.image
    let window = NSWindow(contentRect: rect, styleMask: [.titled, .closable],
                          backing: .buffered, defer: false)
    window.isReleasedWhenClosed = false
    defer { window.close() }
    window.title = "Splat Apple · Display verification"
    window.contentView = view
    window.center()
    window.orderFront(nil)
    window.display()
    CATransaction.flush()
    guard window.isVisible, view.window === window, view.bounds == rect,
          let raster = CGContext(data: nil, width: width, height: height,
              bitsPerComponent: 8, bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
              bitmapInfo: CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue),
          let storage = raster.data else { throw Verification.image }

    let graphics = NSGraphicsContext(cgContext: raster, flipped: false)
    view.displayIgnoringOpacity(view.bounds, in: graphics)
    raster.flush()
    let bytes = storage.assumingMemoryBound(to: UInt8.self)
    var rgb = Data(capacity: width * height * 3)
    for offset in stride(from: 0, to: width * height * 4, by: 4) {
        guard bytes[offset + 3] == 255 else { throw Verification.image }
        rgb.append(bytes.advanced(by: offset), count: 3)
    }
    let actual = digest(rgb)
    guard actual == frame.record.rgb else { throw Verification.image }
    print("PASS window and 1:1 view raster \(frame.record.key) \(width)x\(height) RGB SHA-256 \(actual)")
}

@MainActor
func displayTest(_ frames: [Frame]) throws {
    guard frames.count == 8, CommandLine.arguments.count == 3 else { throw Verification.image }
    let root = URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true)
    for (scene, index) in [("room", 0), ("kitchen", 4)] {
        let path = root.appendingPathComponent(scene + ".splat")
        guard try matchCheckpoint(path, frames: frames) == index else { throw Verification.checkpoint }
    }
    let png = root.appendingPathComponent(frames[0].record.key + ".png")
    guard (try? matchCheckpoint(png, frames: frames)) == nil else { throw Verification.checkpoint }
    print("PASS checkpoint indices 0 and 4, rejected PNG as checkpoint")

    let files = FileManager.default
    let scratch = files.temporaryDirectory.appendingPathComponent("Splat Apple \(UUID().uuidString)")
    try files.createDirectory(at: scratch, withIntermediateDirectories: false,
                              attributes: [.posixPermissions: 0o700])
    defer { try? files.removeItem(at: scratch) }
    for (index, frame) in frames.enumerated() {
        try displayFrame(frame)
        let url = scratch.appendingPathComponent(frame.record.key + ".png")
        try savePreview(frame, to: url)
        guard try Data(contentsOf: url) == frame.data else { throw Verification.image }
        let other = frames[(index + 1) % frames.count]
        guard (try? savePreview(other, to: url)) == nil,
              try Data(contentsOf: url) == frame.data else { throw Verification.image }
    }
    print("PASS \(frames.count) byte-exact exports and no-overwrite checks")
}
