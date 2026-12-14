import Foundation
import Metal
import simd

// The interactive renderer uses conventional source-over alpha, unlike the training compositor.
// Single-flight ownership covers the mutable Metal buffers through GPU completion.
private enum EngineError: Error {
    case population, allocation, invalidPose, invalidTarget, busy, encode
}

private let flightShader = """
#include <metal_stdlib>
using namespace metal;

struct SplatData { float4 center, color, diagonal, crossTerms; };
struct Projection { float4 meanAndInvSigma, extentAndCorrelation; };
struct Vertex {
    float4 position [[position]];
    float2 normalized;
    float2 correlation [[flat]];
    float4 color [[flat]];
};

vertex Vertex flyVertex(uint corner [[vertex_id]], uint index [[instance_id]],
                        device const SplatData *scene [[buffer(0)]],
                        device const Projection *projections [[buffer(1)]],
                        device const uint2 *order [[buffer(2)]],
                        constant float4 &viewport [[buffer(3)]]) {
    uint id = order[index].y;
    Projection p = projections[id];
    float2 side = float2((corner & 1u) ? 1.f : -1.f, (corner & 2u) ? 1.f : -1.f);
    float2 offset = side * p.extentAndCorrelation.xy * viewport.z;
    float2 center = p.meanAndInvSigma.xy + 0.5f;
    float2 ndc = (center + offset) * viewport.xy + float2(-1.f, 1.f);
    Vertex v;
    v.position = float4(ndc, 0.f, 1.f);
    v.normalized = offset * p.meanAndInvSigma.zw;
    v.correlation = p.extentAndCorrelation.zw;
    v.color = scene[id].color;
    return v;
}

fragment float4 flyFragment(Vertex v [[stage_in]]) {
    float2 d = v.normalized;
    float r = v.correlation.x;
    float e = d.x - r*d.y;
    float distance2 = e*e*v.correlation.y + d.y*d.y;
    if (distance2 > 3.33f*3.33f) discard_fragment();
    float alpha = min(0.99f, v.color.a * exp(-0.5f*distance2));
    if (alpha < 1.f/255.f) discard_fragment();
    return float4(v.color.rgb, alpha);
}
"""

// CPU planner over shared memory. Scratch and radix histograms are allocated once.
// No device is required to test the same planning and sorting code.
struct FlightPlan {
    typealias Key = SIMD2<UInt32>
    static let budget = 48_000_000
    private var scratch: [Key]
    private var low = [Int32](repeating: 0, count: 65536)
    private var high = [Int32](repeating: 0, count: 65536)
    private(set) var visible = 0
    private(set) var area = 0
    private(set) var scale: Float = 1

    init(capacity: Int) throws {
        guard (1...400_000).contains(capacity) else { throw EngineError.population }
        scratch = [Key](repeating: .zero, count: capacity)
    }

    @inline(__always)
    private func covariance(_ s: Splat, _ v: SIMD3<Float>) -> SIMD3<Float> {
        let b = s.cross
        return SIMD3(s.diag.x*v.x + b.x*v.y + b.y*v.z,
                     b.x*v.x + s.diag.y*v.y + b.z*v.z,
                     b.y*v.x + b.z*v.y + s.diag.z*v.z)
    }

    mutating func generate(_ points: UnsafeBufferPointer<Splat>, _ pose: Pose,
                           width: Int, height: Int,
                           projections: UnsafeMutableBufferPointer<SIMD4<Float>>,
                           order: UnsafeMutableBufferPointer<Key>) throws {
        guard points.count == scratch.count, projections.count == points.count*2,
              order.count == points.count, (1...1280).contains(width), (1...720).contains(height)
        else { throw EngineError.invalidTarget }
        let lens = pose.lens
        guard lens.x > 0, lens.y > 0, all(abs(lens) .< SIMD4(repeating: 1e7)),
              all(abs(pose.eye) .< SIMD3(repeating: Float.greatestFiniteMagnitude)),
              [pose.right, pose.down, pose.forward].allSatisfy({ abs(simd_length_squared($0)-1) < 0.002 }),
              abs(simd_dot(pose.right, pose.down)) < 0.002,
              abs(simd_dot(pose.right, pose.forward)) < 0.002,
              abs(simd_dot(pose.down, pose.forward)) < 0.002
        else { throw EngineError.invalidPose }

        visible = 0
        low.withUnsafeMutableBufferPointer { $0.update(repeating: 0) }
        high.withUnsafeMutableBufferPointer { $0.update(repeating: 0) }
        var quadratic = 0.0, linear = 0.0
        for i in points.indices {
            let s = points[i]
            if s.color.w < 1.0/255.0 { continue }
            let delta = SIMD3(s.center.x, s.center.y, s.center.z) - pose.eye
            let z = simd_dot(delta, pose.forward)
            guard z > 0.01, z.isFinite else { continue }
            let x = simd_dot(delta, pose.right)/z
            let y = simd_dot(delta, pose.down)/z
            let u = lens.x*x + lens.z, v = lens.y*y + lens.w
            guard u >= -128, u <= Float(width-1)+128, v >= -128, v <= Float(height-1)+128 else { continue }
            let j = (lens.x/z) * (pose.right - x*pose.forward)
            let k = (lens.y/z) * (pose.down - y*pose.forward)
            let sj = covariance(s, j), sk = covariance(s, k)
            let a = simd_dot(j, sj) + 0.3, b = simd_dot(k, sj), c = simd_dot(k, sk) + 0.3
            guard a > 0, c > 0, a.isFinite, b.isFinite, c.isFinite else { continue }
            let sx = sqrt(a), sy = sqrt(c)
            let ex = min(128, 3.33*sx), ey = min(128, 3.33*sy)
            guard u+ex >= 0, u-ex <= Float(width-1), v+ey >= 0, v-ey <= Float(height-1) else { continue }
            let r = min(1, max(-1, (b/sx)/sy))
            projections[2*i] = SIMD4(u, v, 1/sx, 1/sy)
            projections[2*i+1] = SIMD4(ex, ey, r, 1/max(1e-6, 1-r*r))
            // Positive float bit patterns are monotone. Complement to sort far to near.
            let key = ~z.bitPattern
            order[visible] = Key(key, UInt32(i))
            low[Int(key & 65535)] += 1
            high[Int(key >> 16)] += 1
            visible += 1
            quadratic += 4 * Double(ex) * Double(ey)
            linear += 2 * (Double(ex) + Double(ey))
        }

        // Sum conservative pixel footprints (2*s*ex+1)(2*s*ey+1). If necessary
        // shrink the clipping rectangles uniformly, never drop a tail of rows.
        let room = Double(Self.budget - visible)
        scale = quadratic + linear <= room ? 1 :
            Float(2*room / (linear + sqrt(linear*linear + 4*quadratic*room))).nextDown
        let f = Double(scale)
        area = Int(ceil((quadratic*f+linear)*f)) + visible
        guard area <= Self.budget else { throw EngineError.invalidTarget }
        if visible < 2 { return }
        var left: Int32 = 0, right: Int32 = 0
        for i in 0..<65536 {
            let l = low[i], h = high[i]
            low[i] = left
            high[i] = right
            left += l
            right += h
        }
        for i in 0..<visible {
            let entry = order[i], bucket = Int(entry.x & 65535)
            scratch[Int(low[bucket])] = entry
            low[bucket] += 1
        }
        for i in 0..<visible {
            let entry = scratch[i], bucket = Int(entry.x >> 16)
            order[Int(high[bucket])] = entry
            high[bucket] += 1
        }
    }
}

final class Engine {
    private let pipeline: MTLRenderPipelineState
    private let scene, projections, order: MTLBuffer
    private let count: Int
    private var plan: FlightPlan
    private let available = DispatchSemaphore(value: 1)
    var lastVisible: Int { plan.visible }
    var lastArea: Int { plan.area }
    var lastScale: Float { plan.scale }

    init(device: MTLDevice, points: [Splat]) throws {
        count = points.count
        plan = try FlightPlan(capacity: count)
        guard MemoryLayout<Splat>.stride == 64,
              points.allSatisfy({ p in
                  [p.center, p.diag, p.cross].allSatisfy { vec in
                      vec.x.isFinite && vec.y.isFinite && vec.z.isFinite
                  } && all(p.color .>= SIMD4(repeating: 0)) && all(p.color .<= SIMD4(repeating: 1))
              }) else { throw EngineError.population }
        guard let scene = points.withUnsafeBytes({ raw in
                  device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)
              }),
              let projections = device.makeBuffer(length: count*32, options: .storageModeShared),
              let order = device.makeBuffer(length: count*8, options: .storageModeShared)
        else { throw EngineError.allocation }
        self.scene = scene
        self.projections = projections
        self.order = order
        let options = MTLCompileOptions()
        if #available(macOS 15, *) { options.mathMode = .safe } else { options.fastMathEnabled = false }
        let library = try device.makeLibrary(source: flightShader, options: options)
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "flyVertex")
        descriptor.fragmentFunction = library.makeFunction(name: "flyFragment")
        let color = descriptor.colorAttachments[0]!
        color.pixelFormat = .bgra8Unorm
        color.isBlendingEnabled = true
        color.sourceRGBBlendFactor = .sourceAlpha
        color.sourceAlphaBlendFactor = .one
        color.destinationRGBBlendFactor = .oneMinusSourceAlpha
        color.destinationAlphaBlendFactor = .oneMinusSourceAlpha
        pipeline = try device.makeRenderPipelineState(descriptor: descriptor)
    }

    func encode(_ command: MTLCommandBuffer, target: MTLTexture, camera: Pose) throws {
        guard target.device.registryID == scene.device.registryID, command.device.registryID == scene.device.registryID,
              target.textureType == .type2D, target.pixelFormat == .bgra8Unorm, target.sampleCount == 1,
              !target.isFramebufferOnly, target.usage.contains(.renderTarget), command.status == .notEnqueued
        else { throw EngineError.invalidTarget }
        let gate = available
        guard gate.wait(timeout: .now()) == .success else { throw EngineError.busy }
        var encoded = false
        defer { if !encoded { gate.signal() } }
        let w = target.width, h = target.height
        try plan.generate(UnsafeBufferPointer(start: scene.contents().assumingMemoryBound(to: Splat.self), count: count),
                          camera, width: w, height: h,
                          projections: UnsafeMutableBufferPointer(start: projections.contents()
                            .assumingMemoryBound(to: SIMD4<Float>.self), count: 2*count),
                          order: UnsafeMutableBufferPointer(start: order.contents()
                            .assumingMemoryBound(to: FlightPlan.Key.self), count: count))
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1)
        pass.colorAttachments[0].storeAction = .store
        guard let encoder = command.makeRenderCommandEncoder(descriptor: pass) else { throw EngineError.encode }
        if plan.visible > 0 {
            var viewport = SIMD4<Float>(2/Float(w), -2/Float(h), plan.scale, 0)
            encoder.setRenderPipelineState(pipeline)
            encoder.setVertexBuffer(scene, offset: 0, index: 0)
            encoder.setVertexBuffer(projections, offset: 0, index: 1)
            encoder.setVertexBuffer(order, offset: 0, index: 2)
            encoder.setVertexBytes(&viewport, length: 16, index: 3)
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: plan.visible)
        }
        encoder.endEncoding()
        command.addCompletedHandler { _ in gate.signal() }
        encoded = true
    }
}
