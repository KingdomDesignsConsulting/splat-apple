import AppKit
import QuartzCore

/// Present the first control in a real window and independently rasterize its
/// view at one pixel per point. The check excludes screen and compositor data.
@MainActor
func displayTest(_ frames: [Frame]) throws {
    guard let frame = frames.first else { throw Verification.image }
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
