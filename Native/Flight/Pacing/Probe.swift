import Foundation
import Metal
import CryptoKit

// Private measurement only. A single in-flight render command owns this storage
// until its completion callback finishes copying the sparse sample.
final class Probe: @unchecked Sendable {
    let storage: MTLBuffer
    let width:Int, height:Int

    init(_ texture:MTLTexture) {
        width = texture.width
        height = texture.height
        guard let buffer = texture.device.makeBuffer(length:width*height*4,options:.storageModeShared) else { exit(9) }
        storage = buffer
    }

    func encode(_ texture:MTLTexture, _ command:MTLCommandBuffer) {
        guard texture.width == width, texture.height == height,
              let blit = command.makeBlitCommandEncoder() else { exit(9) }
        blit.copy(from:texture, sourceSlice:0, sourceLevel:0, sourceOrigin:MTLOrigin(x:0,y:0,z:0),
                  sourceSize:MTLSize(width:width,height:height,depth:1), to:storage,
                  destinationOffset:0,destinationBytesPerRow:width*4,destinationBytesPerImage:width*height*4)
        blit.endEncoding()
    }

    func read() -> [UInt64] {
        let pixels = storage.contents().assumingMemoryBound(to:UInt32.self)
        let step = width/80
        var sampled = [UInt32]()
        sampled.reserveCapacity(80*45)
        for y in stride(from:step/2,to:height,by:step) {
            for x in stride(from:step/2,to:width,by:step) {
                let pixel = pixels[y*width+x]
                guard pixel >> 24 == 255 else { exit(9) }
                sampled.append(pixel)
            }
        }
        guard sampled.count == 3600, sampled.contains(where: { $0 & 0x00ffffff != 0 }) else { exit(9) }
        let digest = sampled.withUnsafeBytes { SHA256.hash(data: Data($0)) }
        return digest.withUnsafeBytes { raw in
            (0..<4).map { raw.loadUnaligned(fromByteOffset:$0*8,as:UInt64.self).littleEndian }
        }
    }
}
