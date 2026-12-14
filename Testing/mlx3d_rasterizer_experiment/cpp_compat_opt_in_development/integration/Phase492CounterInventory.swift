// macOS capability inventory only. No queue, command buffer, sampling or dispatch.
import Foundation
import Metal

struct CounterSet: Encodable {
    let name: String
    let counters: [String]
}

struct Device: Encodable {
    let name: String
    let isSystemDefault: Bool
    let counterSetsAvailable: Bool
    let counterSets: [CounterSet]
    let samplingBoundaries: [String: Bool]
}

struct Inventory: Encodable {
    let phase = "492"
    let scope = "Metal capability inventory"
    let commandBuffersSubmitted = 0
    let samplesCollected = 0
    let status: String
    let devices: [Device]
}

let systemID = MTLCreateSystemDefaultDevice()?.registryID
let devices = MTLCopyAllDevices().map { device -> Device in
    let sets = device.counterSets
    return Device(
        name: device.name,
        isSystemDefault: device.registryID == systemID,
        counterSetsAvailable: sets != nil,
        counterSets: (sets ?? []).map { group in
            CounterSet(name: group.name, counters: group.counters.map { $0.name })
        },
        samplingBoundaries: [
            "stage": device.supportsCounterSampling(.atStageBoundary),
            "draw": device.supportsCounterSampling(.atDrawBoundary),
            "dispatch": device.supportsCounterSampling(.atDispatchBoundary),
            "tileDispatch": device.supportsCounterSampling(.atTileDispatchBoundary),
            "blit": device.supportsCounterSampling(.atBlitBoundary)
        ]
    )
}
let available = devices.contains { $0.isSystemDefault }
let report = Inventory(status: available ? "INVENTORIED" : "INCOMPLETE", devices: devices)
let encoder = JSONEncoder()
encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
var data = try encoder.encode(report)
data.append(10)
try FileHandle.standardOutput.write(contentsOf: data)
if !available { exit(1) }
