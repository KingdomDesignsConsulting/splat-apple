import AppKit
import ImageIO

struct Frame {
    let record: Record
    let image: CGImage
    let data: Data

    init(root: URL, record: Record) throws {
        self.record = record
        data = try checkedBytes(root.appendingPathComponent(record.key + ".png"),
                                limit: 8 << 20, expected: record.png)
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              CGImageSourceGetCount(source) == 1,
              CGImageSourceGetType(source) as String? == "public.png",
              let decoded = CGImageSourceCreateImageAtIndex(source, 0, nil),
              decoded.width == record.width, decoded.height == record.height,
              decoded.bitsPerComponent == 8, decoded.colorSpace?.model == .rgb,
              let raw = decoded.copy(colorSpace: CGColorSpaceCreateDeviceRGB()),
              let context = CGContext(data: nil, width: raw.width, height: raw.height,
                  bitsPerComponent: 8, bytesPerRow: 4 * raw.width, space: CGColorSpaceCreateDeviceRGB(),
                  bitmapInfo: CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue),
              let buffer = context.data else { throw Verification.image }
        context.draw(raw, in: CGRect(x: 0, y: 0, width: raw.width, height: raw.height))
        let pixels = buffer.assumingMemoryBound(to: UInt8.self)
        var rgb = Data(capacity: raw.width * raw.height * 3)
        for i in stride(from: 0, to: 4 * raw.width * raw.height, by: 4) {
            rgb.append(pixels.advanced(by: i), count: 3)
        }
        guard digest(rgb) == record.rgb, let verified = context.makeImage() else { throw Verification.image }
        image = verified
    }

    static func load(_ root: URL) throws -> [Frame] {
        try verifiedCatalog(root).map { try Frame(root: root, record: $0) }
    }
}

final class FrameView: NSView {
    var image: CGImage? { didSet { needsDisplay = true } }

    override func draw(_ dirtyRect: NSRect) {
        guard let image, let context = NSGraphicsContext.current?.cgContext else { return }
        let scale = min(bounds.width / CGFloat(image.width), bounds.height / CGFloat(image.height))
        let w = CGFloat(image.width) * scale, h = CGFloat(image.height) * scale
        context.interpolationQuality = scale == 1 ? .none : .high
        context.draw(image, in: CGRect(x: bounds.midX - w/2, y: bounds.midY - h/2, width: w, height: h))
    }
}
