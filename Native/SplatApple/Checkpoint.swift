import Foundation
import CryptoKit
import Darwin

struct Record: Decodable {
    let scene, camera, checkpoint, png, rgb: String
    let index, width, height, step, interactions: Int
    var key: String { "\(scene)-\(index)" }
}

enum Verification: Error {
    case file(String), checkpoint, image
}

func digest(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

func checkedBytes(_ url: URL, limit: Int, expected: String) throws -> Data {
    let failure = Verification.file(url.lastPathComponent)
    let fd = open(url.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
    guard fd >= 0 else { throw failure }
    let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    defer { try? handle.close() }
    var info = stat()
    guard fstat(fd, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG,
          info.st_size > 0, info.st_size <= limit,
          let data = try handle.read(upToCount: limit + 1),
          data.count == info.st_size, digest(data) == expected else { throw failure }
    return data
}

private struct Header: Decodable {
    let version, steps, population, sh: Int
    let checksums: [String: String]
}

func validateModel(_ url: URL, against record: Record) throws {
    let model = try checkedBytes(url, limit: 1 << 20, expected: record.checkpoint)
    guard model.count >= 44, model.prefix(8) == Data("SPLATGS2".utf8) else {
        throw Verification.checkpoint
    }
    let length = model.withUnsafeBytes { Int($0.loadUnaligned(fromByteOffset: 8, as: UInt32.self).littleEndian) }
    guard length <= 16384, 44 + length <= model.count else { throw Verification.checkpoint }
    let bytes = model[44..<(44 + length)]
    let header = try JSONDecoder().decode(Header.self, from: bytes)
    guard Data(SHA256.hash(data: bytes)) == model[12..<44], header.version == 2,
          header.sh == 0, header.steps == record.step, header.population == 4096,
          header.checksums.count == 19 else { throw Verification.checkpoint }
    var offset = 44 + length
    func consume(_ key: String, _ stride: Int) throws {
        let end = offset + stride * header.population
        guard end <= model.count, digest(model[offset..<end]) == header.checksums[key] else {
            throw Verification.checkpoint
        }
        offset = end
    }
    for group in ["parameter", "m", "v"] {
        for (name, stride) in [("means",12), ("scales",12), ("quaternions",16), ("opacities",4), ("sh_coeffs",12)] {
            try consume(group + "_" + name, stride)
        }
    }
    try consume("ids", 8)
    try consume("parents", 8)
    try consume("score", 4)
    try consume("observations", 4)
    guard offset == model.count else { throw Verification.checkpoint }
}

func verifiedCatalog(_ root: URL) throws -> [Record] {
    let bytes = try checkedBytes(root.appendingPathComponent("catalog.json"), limit: 16384,
        expected: "d970e9b6901f52b304ff9111da4bfe08513f22f702fb80d278a57631d1d30c10")
    let records = try JSONDecoder().decode([Record].self, from: bytes)
    for record in records where record.index == 0 {
        try validateModel(root.appendingPathComponent(record.scene + ".splat"), against: record)
    }
    return records
}
